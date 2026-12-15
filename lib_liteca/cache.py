# Grouped Residual Cache (LiteCA-style block cache) adapted for SD WebUI Forge Neo.
# Based on comfyui-zld/feature_cache.py (LiteCa, arXiv 2612.06318).

import functools
import inspect
import logging

import torch
from backend.logging import setup_logger

logger = logging.getLogger("LiteCA")
setup_logger(logger)

BLOCK_PATHS = [
    ["double_blocks", "single_blocks"],  # Flux / Flux.2 / Klein / Chroma
    ["transformer_blocks"],              # QwenImage / QwenImage 2.1
    ["layers"],                          # Lumina2 / Z-Image / MOSS Image
    ["blocks"],                          # Wan / Anima / Krea 2
    ["patch_blocks", "pixel_blocks"],    # PixDiT / PiD
]


def _flat(v):
    if isinstance(v, (tuple, list)):
        return list(v)
    return [v]


def _rebuild(like, items):
    if isinstance(like, tuple):
        return tuple(items)
    if isinstance(like, list):
        return list(items)
    return items[0]


def _shape_key(ts):
    return tuple(tuple(t.shape) for t in ts)


def find_blocks(dm):
    """Return [(path, index, module)] for the denoiser's active main block list(s) in execution order."""
    skip_mmdit = set(getattr(dm, "skip_mmdit", ()) or ())
    skip_dit = set(getattr(dm, "skip_dit", ()) or ())

    for paths in BLOCK_PATHS:
        out = []
        for path in paths:
            try:
                ml = dm.get_submodule(path)
            except AttributeError:
                ml = None
            if not isinstance(ml, torch.nn.ModuleList) or len(ml) == 0:
                continue
            skipped = skip_mmdit if path == "double_blocks" else (skip_dit if path == "single_blocks" else ())
            out.extend((path, i, m) for i, m in enumerate(ml) if i not in skipped)
        if len(out) >= 2:
            return out
    return []


def _partition_groups(found, groups):
    """Partition blocks into contiguous groups without straddling different block-list segments."""
    n = len(found)
    segments = []
    start = 0
    for j in range(1, n):
        if found[j][0] != found[j - 1][0]:
            segments.append((start, j))
            start = j
    segments.append((start, n))

    n_seg = len(segments)
    if n_seg == 1:
        g_total = max(1, min(int(groups), n))
        bounds = [round(k * n / g_total) for k in range(g_total + 1)]
        return [(bounds[g], bounds[g + 1] - 1) for g in range(g_total)]

    lengths = [b - a for a, b in segments]
    g_target = max(n_seg, min(int(groups), n))
    alloc = [1] * n_seg
    rem = g_target - n_seg
    if rem > 0:
        ideals = [g_target * length / n for length in lengths]
        for _ in range(rem):
            best = max(
                (s for s in range(n_seg) if alloc[s] < lengths[s]),
                key=lambda s: ideals[s] - alloc[s],
            )
            alloc[best] += 1

    ranges = []
    for (seg_start, seg_end), g_seg in zip(segments, alloc):
        seg_len = seg_end - seg_start
        seg_bounds = [seg_start + round(k * seg_len / g_seg) for k in range(g_seg + 1)]
        for k in range(g_seg):
            ranges.append((seg_bounds[k], seg_bounds[k + 1] - 1))
    return ranges


class CacheState:
    def __init__(self, found, groups=4, interval=3, warmup=3, final=1, order=1, calibrate=True, lambda_max=1.5, total_steps=0):
        self.n = len(found)
        ranges = _partition_groups(found, groups)
        self.G = len(ranges)
        self.gstart, self.gend, self.group_of = {}, {}, {}
        for g, (a, b) in enumerate(ranges):
            self.gstart[g], self.gend[g] = a, b
            for j in range(a, b + 1):
                self.group_of[j] = g
        self.interval = max(1, int(interval))
        self.warmup = max(1, int(warmup))
        self.final = max(0, int(final))
        self.order = int(order)
        self.calibrate = bool(calibrate)
        self.lambda_max = float(lambda_max)
        self.total_steps = max(0, int(total_steps))
        self.cur = None
        self.okeys = {}
        self.otype = {}
        self.nstreams = {}
        self.reset()

    def reset(self):
        self.sched = None
        self.hist = {}
        self.lam = {}
        self.last_step = {}
        self.last_sigma = {}
        self.bad_groups = set()
        self.stats = {"anchor": 0, "skip": 0, "lam": [], "peak": 0, "printed": False}

    def begin(self, to, sigma_t, input_shape):
        sigma = float(sigma_t.flatten()[0]) if torch.is_tensor(sigma_t) else float(sigma_t)
        if sigma <= 0:
            self.cur = None
            return

        key = (
            tuple(to.get("cond_or_uncond", ()) or ())
            + tuple(str(u) for u in (to.get("uuids", ()) or ()))
            + (tuple(input_shape),)
        )

        # Forge Neo's KDiffusionSampler sets "sampling_sigmas"; ComfyUI sets "sample_sigmas".
        ss = to.get("sampling_sigmas")
        if ss is None:
            ss = to.get("sample_sigmas")

        if ss is not None:
            ss = ss.flatten().float().cpu()
            n = ss.numel() - 1
            if n <= 0:
                self.cur = None
                return
            if self.sched is None or self.sched.shape != ss.shape or not torch.allclose(self.sched, ss):
                self.reset()
                self.sched = ss
            i = int(torch.argmin((ss[:-1] - sigma).abs()))
            if i < self.last_step.get(key, -1):
                self.reset()
                self.sched = ss
            self.last_step[key] = i
        elif self.total_steps > 0:
            # Fallback for samplers that do not populate sampling_sigmas (e.g. CompVisSampler).
            prev_sigma = self.last_sigma.get(key)
            if prev_sigma is not None and sigma > prev_sigma + 1e-6:
                self.reset()
                prev_sigma = None
            if prev_sigma is not None and abs(sigma - prev_sigma) <= 1e-8:
                i = self.last_step[key]
            else:
                i = self.last_step.get(key, -1) + 1
            self.last_sigma[key] = sigma
            self.last_step[key] = i
            n = self.total_steps
        else:
            self.cur = None
            return

        have = self._has_history(key + (0,))
        anchor = self.is_anchor(i, n) or not have
        self.cur = {
            "key": key,
            "base": key,
            "step": i,
            "n": n,
            "sigma": sigma,
            "anchor": anchor,
            "inp": {},
            "fallback": set(),
            "pass": -1,
        }
        self.stats["anchor" if anchor else "skip"] += 1

    def enter_block(self, j):
        cur = self.cur
        if j == 0:
            cur["pass"] += 1
            cur["key"] = cur["base"] + (cur["pass"],)
            cur["fallback"].clear()
            cur["pass_full"] = not cur["anchor"] and not self._has_history(cur["key"])
        return cur["anchor"] or cur.get("pass_full", False)

    def _has_history(self, key):
        # Uncacheable groups never record history; they always run and must not force every step to be an anchor.
        h = self.hist.get(key, {})
        return len(self.bad_groups) < self.G and all(h.get(g) for g in range(self.G) if g not in self.bad_groups)

    def is_anchor(self, i, n):
        if i < self.warmup or i >= n - self.final:
            return True
        return (i - self.warmup) % self.interval == 0

    def end(self):
        cur = self.cur
        self.cur = None
        if cur is not None and cur["step"] >= cur["n"] - 1 and not self.stats["printed"]:
            self.report()

    def record(self, key, g, sigma, R):
        h = self.hist.setdefault(key, {}).setdefault(g, [])
        if self.calibrate and self.order >= 1 and len(h) >= 2:
            (s_pp, R_pp), (s_p, R_p) = h[-2], h[-1]
            ds = s_p - s_pp
            if abs(ds) > 1e-8 and abs(sigma - s_p) > 1e-8:
                num = den = 0.0
                for a, p, pp in zip(R, R_p, R_pp):
                    u = (p.float() - pp.float()) / ds * (sigma - s_p)
                    y = a.float() - p.float()
                    num += float((u * y).sum())
                    den += float((u * u).sum())
                if den > 0:
                    lam = min(max(num / den, 0.0), self.lambda_max)
                    self.lam.setdefault(key, {})[g] = lam
                    if len(self.stats["lam"]) < 4096:
                        self.stats["lam"].append(lam)
        entry = (sigma, [r.detach() for r in R])
        if h and abs(h[-1][0] - sigma) < 1e-8:
            h[-1] = entry
        else:
            h.append(entry)
            keep = 2 if self.order >= 1 else 1
            del h[:-keep]
        self.stats["peak"] = max(self.stats["peak"], self.nbytes())

    def forecast(self, key, g, sigma, like):
        h = self.hist.get(key, {}).get(g, [])
        if not h:
            return None
        s_a, R_a = h[-1]
        if _shape_key(R_a) != _shape_key(like):
            return None
        if self.order < 1 or len(h) < 2:
            return R_a
        s_p, R_p = h[-2]
        ds = s_a - s_p
        if abs(ds) < 1e-8:
            return R_a
        lam = self.lam.get(key, {}).get(g, 1.0)
        f = lam * (sigma - s_a) / ds
        return [(a.float() + f * (a.float() - p.float())).to(a.dtype) for a, p in zip(R_a, R_p)]

    def nbytes(self):
        tot = 0
        for hk in self.hist.values():
            for lst in hk.values():
                for _, R in lst:
                    tot += sum(t.numel() * t.element_size() for t in R)
        return tot

    def report(self):
        st = self.stats
        st["printed"] = True
        tot = st["anchor"] + st["skip"]
        lam = st["lam"]
        ls = f"; fitted lambda mean {sum(lam) / len(lam):.2f} (min {min(lam):.2f}, max {max(lam):.2f})" if lam else ""
        bad = f"; groups {sorted(self.bad_groups)} could not be cached (shape change) and always ran" if self.bad_groups else ""
        msg = (
            f"{st['skip']} of {tot} model calls skipped blocks ({self.G} groups, order {self.order})"
            f"{ls}; cache peak {st['peak'] / 2**20:.1f} MiB{bad}"
        )
        logger.info(msg)
        return msg


def _state_of(d, keys):
    items, struct = [], []
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        f = _flat(v)
        struct.append((k, v, len(f)))
        items.extend(f)
    return items, struct


def _unflatten(items, struct):
    out, o = {}, 0
    for k, like, n in struct:
        out[k] = _rebuild(like, items[o : o + n])
        o += n
    return out


class _ReplaceHook:
    def __init__(self, st, j, inner=None):
        self.st = st
        self.j = j
        self.g = st.group_of[j]
        self.first = j == st.gstart[self.g]
        self.last = j == st.gend[self.g]
        self.inner = inner
        self._full = False

    @torch.compiler.disable
    def _pre(self, args):
        st = self.st
        cur = st.cur
        self._full = False
        if cur is None:
            return True, None
        full = st.enter_block(self.j)
        g = self.g
        if g in st.bad_groups:
            return True, None
        if full:
            self._full = True
            if self.first:
                # Snapshot per-key so models whose args include "txt" but out only returns "img" (e.g. Wan) still match.
                snap_keys = st.okeys.get(self.j, ("img", "txt"))
                cur["inp"][g] = {
                    k: [t.detach().clone() for t in _flat(args[k])]
                    for k in snap_keys
                    if args.get(k) is not None
                }
            return True, None

        if g in cur["fallback"]:
            return True, None
        keys = st.okeys.get(self.j, ("img",))
        ins, struct = _state_of(args, keys)
        if self.first:
            r = st.forecast(cur["key"], g, cur["sigma"], ins)
            if r is None:
                cur["fallback"].add(g)
                return True, None
            ins = [a + b.to(a.dtype) for a, b in zip(ins, r)]
        return False, _unflatten(ins, struct)

    @torch.compiler.disable
    def _post(self, out):
        full = self._full
        self._full = False
        if not full:
            return out
        st = self.st
        cur = st.cur
        if cur is None:
            return out
        g = self.g
        if g in st.bad_groups:
            return out
        keys = tuple(k for k in ("img", "txt") if k in out)
        st.okeys[self.j] = keys
        if self.last and g in cur["inp"]:
            outs, _ = _state_of(out, keys)
            inp_map = cur["inp"].pop(g)
            ins = [t for k in keys for t in inp_map.get(k, ())]
            if _shape_key(outs) != _shape_key(ins):
                if g not in st.bad_groups:
                    logger.warning(f"Group {g}: block output does not match group input; running uncached.")
                st.bad_groups.add(g)
            else:
                st.record(
                    cur["key"],
                    g,
                    cur["sigma"],
                    [(o.detach().float() - i_.float()).to(o.dtype) for o, i_ in zip(outs, ins)],
                )
        return out

    def __call__(self, args, extra):
        run, skip_out = self._pre(args)
        if not run:
            return skip_out
        if self.inner is not None:
            out = self.inner(args, extra)
        else:
            out = extra["original_block"](args)
        return self._post(out)


def make_replace(st, j, inner=None):
    return _ReplaceHook(st, j, inner=inner)


class _ObjectForwardHook:
    """Fallback for block lists that bypass patches_replace (Lumina2/Z-Image, Anima, Krea 2, PixDiT)."""

    def __init__(self, block, st, j, prev_forward=None):
        self.block = block
        self.cls_forward = type(block).forward
        self.prev_forward = prev_forward
        self.st = st
        self.j = j
        self.g = st.group_of[j]
        self.first = j == st.gstart[self.g]
        self.last = j == st.gend[self.g]
        self._in_shapes = None

    @torch.compiler.disable
    def _pre(self, args, kwargs):
        st = self.st
        cur = st.cur
        self._in_shapes = None
        if cur is None:
            return True, None
        full = st.enter_block(self.j)
        g = self.g
        if g in st.bad_groups:
            return True, None

        if args:
            h0 = args[0]
            h1 = args[1] if len(args) >= 2 and torch.is_tensor(args[1]) else None
        else:
            kk = next((k for k in ("hidden_states", "x") if k in kwargs), None)
            if kk is None:
                st.bad_groups.add(g)
                return True, None
            h0, h1 = kwargs[kk], None

        if not torch.is_tensor(h0):
            st.bad_groups.add(g)
            return True, None

        if full:
            self._in_shapes = (h0.shape, h1.shape if h1 is not None else None)
            if self.first:
                ns = st.nstreams.get(g)
                if ns == 1 or h1 is None:
                    cur["inp"][g] = [h0.detach().clone()]
                else:
                    cur["inp"][g] = [h0.detach().clone(), h1.detach().clone()]
            return True, None

        if g in cur["fallback"]:
            return True, None
        ns = st.nstreams.get(g, 1)
        ins = [h0, h1] if (ns == 2 and h1 is not None) else [h0]
        if self.first:
            r = st.forecast(cur["key"], g, cur["sigma"], ins)
            if r is None:
                cur["fallback"].add(g)
                return True, None
            ins = [a + b.to(a.dtype) for a, b in zip(ins, r)]

        ot = st.otype.get(self.j)
        if ot is None:
            return False, ins[0]
        cls, n = ot
        items = ins + [None] * (n - len(ins))
        return False, cls._make(items) if hasattr(cls, "_make") else cls(items)

    @torch.compiler.disable
    def _post(self, out):
        shapes = self._in_shapes
        self._in_shapes = None
        if shapes is None:
            return out
        st = self.st
        cur = st.cur
        if cur is None:
            return out
        g = self.g
        if g in st.bad_groups:
            return out

        h0_shape, h1_shape = shapes
        if isinstance(out, (tuple, list)) and len(out) > 0:
            if (
                len(out) >= 2
                and h1_shape is not None
                and torch.is_tensor(out[0])
                and torch.is_tensor(out[1])
                and out[0].shape == h0_shape
                and out[1].shape == h1_shape
            ):
                outs = [out[0], out[1]]
                st.nstreams[g] = 2
                st.otype[self.j] = (type(out), len(out))
            elif torch.is_tensor(out[0]) and out[0].shape == h0_shape:
                outs = [out[0]]
                st.nstreams[g] = 1
                st.otype[self.j] = (type(out), len(out))
            else:
                if g not in st.bad_groups:
                    logger.warning(f"Group {g}: {type(self.block).__name__} output shape does not match input; running uncached.")
                st.bad_groups.add(g)
                return out
        elif torch.is_tensor(out) and out.shape == h0_shape:
            outs = [out]
            st.nstreams[g] = 1
            st.otype[self.j] = None
        else:
            if g not in st.bad_groups:
                logger.warning(f"Group {g}: {type(self.block).__name__} does not return a tensor like its input; running uncached.")
            st.bad_groups.add(g)
            return out

        if self.last and g in cur["inp"]:
            ins = cur["inp"].pop(g)[: len(outs)]
            if _shape_key(outs) != _shape_key(ins):
                if g not in st.bad_groups:
                    logger.warning(f"Group {g}: block output does not match group input; running uncached.")
                st.bad_groups.add(g)
            else:
                st.record(
                    cur["key"],
                    g,
                    cur["sigma"],
                    [(o.detach().float() - i_.float()).to(o.dtype) for o, i_ in zip(outs, ins)],
                )
        return out

    def __call__(self, *args, **kwargs):
        run, skip_out = self._pre(args, kwargs)
        if not run:
            return skip_out
        if self.prev_forward is not None:
            out = self.prev_forward(*args, **kwargs)
        else:
            out = self.cls_forward(self.block, *args, **kwargs)
        return self._post(out)


def make_object_forward(block, st, j, prev_forward=None):
    return _ObjectForwardHook(block, st, j, prev_forward=prev_forward)


def make_wrapper(st, prev=None):
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        st.begin(c.get("transformer_options", {}), t, x.shape)
        try:
            if prev is not None:
                return prev(apply_model, args)
            return apply_model(x, t, **c)
        finally:
            st.end()

    wrapper.cleanup = st.reset  # called by scripts/liteca.py to free cached residuals after generation
    return wrapper


@functools.cache
def _uses_replace(cls):
    """Whether the denoiser class (or a base) reads patches_replace["dit"] in its own source."""
    for c in cls.__mro__:
        if c.__module__.startswith("torch") or c is object:
            continue
        try:
            src = inspect.getsource(c)
        except (OSError, TypeError):
            continue
        if "patches_replace" in src:
            return True
    return False


def _is_nunchaku(dm, found):
    # Name check so nunchaku is never imported here. Covers SVDQ Flux, Nunchaku Qwen (mixin) and Z-Image (patched blocks).
    mods = [dm, *(found[0][2].modules() if found else ())]
    return any(c.__name__.startswith(("Nunchaku", "SVDQ")) for m in mods for c in type(m).__mro__)


def _kind_of(path):
    if path == "double_blocks":
        return ("double_block",)
    if path == "single_blocks":
        return ("single_block",)
    return ("double_block", "single_block")


def apply_cache(
    model,
    groups=4,
    interval=3,
    warmup=3,
    final=1,
    order=1,
    calibrate=True,
    lambda_max=1.5,
    total_steps=0,
):
    dm = model.model.diffusion_model
    found = find_blocks(dm)
    if _is_nunchaku(dm, found):
        logger.warning(f"{type(dm).__name__}: SVDQ / Nunchaku models are not supported; skipping LiteCA.")
        return model
    if not found:
        logger.warning(f"{type(dm).__name__}: no supported transformer block list found; skipping LiteCA.")
        return model

    m = model.clone()
    st = CacheState(
        found,
        groups=groups,
        interval=interval,
        warmup=warmup,
        final=final,
        order=order,
        calibrate=calibrate,
        lambda_max=lambda_max,
        total_steps=total_steps,
    )

    if _uses_replace(type(dm)):
        existing = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for j, (path, i, _mod) in enumerate(found):
            for kind in _kind_of(path):
                m.set_model_patch_replace(make_replace(st, j, existing.get((kind, i))), "dit", kind, i)
        how = "block replace patches"
    else:
        for j, (path, i, mod) in enumerate(found):
            patch_key = f"diffusion_model.{path}.{i}.forward"
            prev_forward = m.object_patches.get(patch_key)
            m.add_object_patch(patch_key, make_object_forward(mod, st, j, prev_forward=prev_forward))
        how = "block forward patches"

    prev = m.model_options.get("model_function_wrapper", None)
    m.set_model_unet_function_wrapper(make_wrapper(st, prev))
    logger.info(
        f"{type(dm).__name__}: {len(found)} blocks in {st.G} groups ({how}); "
        f"anchors first {st.warmup} / last {st.final} / every {st.interval}; order {st.order}"
        + (", lambda calibration" if st.calibrate and st.order >= 1 else "")
    )
    return m
