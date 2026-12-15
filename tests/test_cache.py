import importlib.util
import inspect
import sys
import types
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
for _p in (str(TESTS_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if importlib.util.find_spec("backend") is None or importlib.util.find_spec("backend.logging") is None:
    backend_mod = sys.modules.setdefault("backend", types.ModuleType("backend"))
    logging_mod = types.ModuleType("backend.logging")
    logging_mod.setup_logger = lambda _logger: None
    backend_mod.logging = logging_mod
    sys.modules["backend.logging"] = logging_mod

import torch
import torch.nn as nn
from _object_models import AnimaLikeDM, TupleDM

from lib_liteca import apply_cache
from lib_liteca.cache import CacheState, _partition_groups, _uses_replace


class StubPatcher:
    """Minimal ModelPatcher stand-in matching Forge Neo's UnetPatcher API."""

    def __init__(self, dm):
        self.model = types.SimpleNamespace(diffusion_model=dm, apply_model=self._apply_model)
        self.model_options = {"transformer_options": {}}
        self.object_patches = {}
        self.object_patches_backup = {}

    def _apply_model(self, x, t, **c):
        return self.model.diffusion_model(x, t, transformer_options=c.get("transformer_options", {}))

    def clone(self):
        n = StubPatcher(self.model.diffusion_model)
        n.model_options = {
            **self.model_options,
            "transformer_options": {
                **self.model_options.get("transformer_options", {}),
                "patches_replace": {
                    k: v.copy()
                    for k, v in self.model_options.get("transformer_options", {}).get("patches_replace", {}).items()
                },
            },
        }
        n.object_patches = self.object_patches.copy()
        n.object_patches_backup = self.object_patches_backup
        return n

    def set_model_patch_replace(self, patch, name, block_name, number):
        pr = self.model_options["transformer_options"].setdefault("patches_replace", {})
        pr.setdefault(name, {})[(block_name, number)] = patch

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def patch_model(self):
        for k, val in self.object_patches.items():
            obj, attr = self._resolve(k)
            if k not in self.object_patches_backup:
                self.object_patches_backup[k] = getattr(obj, attr)
            setattr(obj, attr, val)

    def unpatch_model(self):
        for k, old in list(self.object_patches_backup.items()):
            obj, attr = self._resolve(k)
            setattr(obj, attr, old)
        self.object_patches_backup.clear()

    def _resolve(self, dotted):
        parts = dotted.split(".")
        obj = self.model
        for p in parts[:-1]:
            obj = getattr(obj, p)
        return obj, parts[-1]


class InputDependentBlock(nn.Module):
    """Residual depends on x via a fixed projection so mis-paired group inputs/outputs are caught."""

    def __init__(self, idx, dim=4):
        super().__init__()
        self.idx = idx
        torch.manual_seed(idx)
        self.register_buffer("proj", torch.randn(dim, dim) * 0.05)
        self.calls = 0

    def forward(self, x, sigma):
        self.calls += 1
        return x + (0.1 + 0.05 * sigma) * (x @ self.proj)


class LinearResidualBlock(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.calls = 0

    def forward(self, x, sigma):
        self.calls += 1
        return x + (0.05 + 0.02 * sigma) * self.scale


class WanLikeDM(nn.Module):
    """Uses patches_replace['dit'] where args has ('img', 'txt') and out returns only ('img',)."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, t, transformer_options={}):
        sigma = float(t.flatten()[0])
        ctx = torch.zeros(x.shape[0], 2, x.shape[2])
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        for i, block in enumerate(self.blocks):
            if ("double_block", i) in blocks_replace:
                def block_wrap(args, _b=block):
                    return {"img": _b(args["img"], sigma)}

                x = blocks_replace[("double_block", i)]({"img": x, "txt": ctx}, {"original_block": block_wrap})["img"]
            else:
                x = block(x, sigma)
        return x


class GrowingBlock(nn.Module):
    """Output is longer than input, so its group can never be cached."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, sigma):
        self.calls += 1
        return torch.cat([x, x[:, :1]], dim=1)


class MultiPassReplaceDM(nn.Module):
    """Runs two passes per call with different shapes on skip steps to test pass-0 fallback -> pass-1 full."""

    def __init__(self, n_blocks=4):
        super().__init__()
        self.blocks = nn.ModuleList([InputDependentBlock(i) for i in range(n_blocks)])
        self.pass_shapes = [(1, 4, 4)]

    def forward(self, x, t, transformer_options={}):
        sigma = float(t.flatten()[0])
        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        out = None
        for shape in self.pass_shapes:
            h = torch.linspace(0.2, 1.0, shape[0] * shape[1] * shape[2]).reshape(shape)
            for i, block in enumerate(self.blocks):
                if ("double_block", i) in blocks_replace:
                    def block_wrap(args, _b=block):
                        return {"img": _b(args["img"], sigma)}

                    h = blocks_replace[("double_block", i)]({"img": h}, {"original_block": block_wrap})["img"]
                else:
                    h = block(h, sigma)
            out = h
        return out


def _step(patcher, x, sigma, sigmas, cou=(0,)):
    wrap = patcher.model_options["model_function_wrapper"]
    to = dict(patcher.model_options["transformer_options"])
    to["cond_or_uncond"] = list(cou)
    to["sampling_sigmas"] = sigmas
    t = torch.full((x.shape[0],), float(sigma))
    return wrap(patcher.model.apply_model, {"input": x, "timestep": t, "c": {"transformer_options": to}})


def test_wan_replace_exact_taylor():
    dm = WanLikeDM([LinearResidualBlock(i + 1) for i in range(6)])
    sigmas = torch.linspace(1.0, 0.0, 9)  # 8 steps -> 6 anchors, 2 skips
    xs = [torch.linspace(0.5, 1.5, 20).reshape(1, 5, 4) + 0.25 * float(s) for s in sigmas[:-1]]
    gt = [dm(x, torch.tensor([float(s)])) for x, s in zip(xs, sigmas[:-1])]
    for b in dm.blocks:
        b.calls = 0

    patched = apply_cache(StubPatcher(dm), groups=2, interval=3, warmup=3, final=1, order=1, calibrate=True)
    outs = [_step(patched, x, s, sigmas) for x, s in zip(xs, sigmas[:-1])]
    for a, b in zip(outs, gt):
        assert (a - b).abs().max().item() < 1e-5
    assert [b.calls for b in dm.blocks] == [6] * 6


def test_input_dependent_group_residual_pairing():
    """Verify recorded group residuals match exact multi-block (out - in) when residuals depend on x."""
    dm = WanLikeDM([InputDependentBlock(i) for i in range(6)])
    sigmas = torch.linspace(1.0, 0.0, 7)  # 6 steps -> anchors 0,1,2,3,5; skip 4
    x_anchor = torch.linspace(-1.0, 1.0, 20).reshape(1, 5, 4)
    x_skip = torch.linspace(0.5, 2.5, 20).reshape(1, 5, 4)

    # Exact total residual of all 6 blocks at anchor step 3 (sigma[3]) on x_anchor
    expected_residual = dm(x_anchor, torch.tensor([float(sigmas[3])])) - x_anchor
    for b in dm.blocks:
        b.calls = 0

    # Order 0 reuses the exact step-3 grouped residuals verbatim on skip step 4:
    # (x_skip + R_g0(s3)) + R_g1(s3) == x_skip + (dm(x_anchor, s3) - x_anchor)
    patched = apply_cache(StubPatcher(dm), groups=2, interval=3, warmup=3, final=1, order=0)
    for s in sigmas[:4]:
        _step(patched, x_anchor, s, sigmas)
    skip_out = _step(patched, x_skip, sigmas[4], sigmas)
    assert [b.calls for b in dm.blocks] == [4] * 6
    assert (skip_out - (x_skip + expected_residual)).abs().max().item() < 1e-5


def test_replace_multipass_fallback_then_full_records_residual():
    dm = MultiPassReplaceDM(n_blocks=4)
    sigmas = torch.linspace(1.0, 0.0, 8)  # 7 steps: anchors 0,1,2,3,6; skips 4,5
    patched = apply_cache(StubPatcher(dm), groups=2, interval=3, warmup=3, final=1, order=1, calibrate=True)

    # Warmup anchors (steps 0..3) run only pass 0 with shape (1, 4, 4)
    dm.pass_shapes = [(1, 4, 4)]
    for s in sigmas[:4]:
        _step(patched, torch.ones(1, 4, 4), s, sigmas)

    # Skip step 4: pass 0 changes shape -> triggers fallback; pass 1 is brand new -> must run full AND record history!
    dm.pass_shapes = [(1, 6, 4), (1, 5, 4)]
    _step(patched, torch.ones(1, 4, 4), sigmas[4], sigmas)

    # Skip step 5: pass 1 now has history and must skip (0 calls for pass 1 blocks; only pass 0 falls back -> +1 call)
    for b in dm.blocks:
        b.calls = 0
    _step(patched, torch.ones(1, 4, 4), sigmas[5], sigmas)
    assert [b.calls for b in dm.blocks] == [1] * 4, f"Pass 1 failed to cache after pass 0 fallback: {[b.calls for b in dm.blocks]}"


def test_partition_groups_and_anchors():
    single = [("blocks", i, None) for i in range(10)]
    assert _partition_groups(single, 3) == [(0, 2), (3, 6), (7, 9)]
    assert _partition_groups(single, 99) == [(i, i) for i in range(10)]
    two = [("double_blocks", i, None) for i in range(4)] + [("single_blocks", i, None) for i in range(8)]
    ranges = _partition_groups(two, 3)
    assert ranges == [(0, 3), (4, 7), (8, 11)]  # never straddles the segment boundary at 4
    assert _partition_groups(two, 1) == [(0, 3), (4, 11)]  # at least one group per segment

    st = CacheState(single, warmup=3, interval=3, final=1)
    assert [i for i in range(10) if st.is_anchor(i, 10)] == [0, 1, 2, 3, 6, 9]
    st = CacheState(single, warmup=2, interval=1, final=0)
    assert all(st.is_anchor(i, 10) for i in range(10))


def test_bad_group_does_not_disable_skipping():
    dm = WanLikeDM([LinearResidualBlock(1), LinearResidualBlock(2), LinearResidualBlock(3), GrowingBlock()])
    sigmas = torch.linspace(1.0, 0.0, 9)  # 8 steps -> anchors 0,1,2,3,6,7; skips 4,5
    patched = apply_cache(StubPatcher(dm), groups=2, interval=3, warmup=3, final=1, order=0)
    st = patched.model_options["model_function_wrapper"].cleanup.__self__
    for s in sigmas[:-1]:
        _step(patched, torch.ones(1, 4, 4), s, sigmas)
    assert st.bad_groups == {1}
    assert st.stats["skip"] == 2
    assert [b.calls for b in dm.blocks] == [6, 6, 8, 8]  # group 0 skipped, bad group 1 always ran


def test_all_groups_bad_counts_no_skips():
    dm = WanLikeDM([GrowingBlock() for _ in range(4)])
    sigmas = torch.linspace(1.0, 0.0, 9)
    patched = apply_cache(StubPatcher(dm), groups=2, interval=3, warmup=3, final=1, order=0)
    st = patched.model_options["model_function_wrapper"].cleanup.__self__
    for s in sigmas[:-1]:
        _step(patched, torch.ones(1, 4, 4), s, sigmas)
    assert st.bad_groups == {0, 1}
    assert st.stats["skip"] == 0


def test_object_hook_namedtuple_output():
    dm = TupleDM(n_blocks=4)
    sigmas = torch.linspace(1.0, 0.0, 9)  # 8 steps -> 2 skips
    x = torch.ones(1, 3, 4)
    gt = dm(x, torch.tensor([1.0]))
    patched = apply_cache(StubPatcher(dm), groups=2, interval=3, warmup=3, final=1, order=1)
    patched.patch_model()
    try:
        outs = [_step(patched, x, s, sigmas) for s in sigmas[:-1]]
    finally:
        patched.unpatch_model()
    assert [b.calls for b in dm.blocks] == [7] * 4  # 1 reference + 6 anchors; 2 skip steps ran no blocks
    for o in outs:
        assert (o - gt).abs().max().item() < 1e-5


def test_nunchaku_bypassed():
    NunchakuWanLike = type("NunchakuWanLike", (WanLikeDM,), {})
    base = StubPatcher(NunchakuWanLike([LinearResidualBlock(1) for _ in range(4)]))
    assert apply_cache(base) is base


def test_object_hook_under_torch_compile():
    torch._dynamo.reset()
    graphs = []

    def count_backend(gm, _example_inputs):
        graphs.append(len(list(gm.graph.nodes)))
        return gm.forward

    dm = AnimaLikeDM(n_blocks=16)
    # Confirm _uses_replace returns False via real module inspection (not exception fallback)
    assert inspect.getsource(sys.modules[type(dm).__module__])
    assert _uses_replace(type(dm)) is False

    base = StubPatcher(dm)
    compiled_dm = torch.compile(dm, backend=count_backend, fullgraph=False)
    sigmas = torch.linspace(1.0, 0.0, 11)  # 10 steps -> 6 anchors, 4 skips

    counts = []
    with torch.no_grad():
        for groups, interval, order in [(4, 3, 1), (8, 2, 1), (2, 4, 0)]:
            base.unpatch_model()
            patched = apply_cache(base, groups=groups, interval=interval, warmup=3, final=1, order=order, calibrate=True)
            patched.patch_model()
            patched.model.diffusion_model = compiled_dm
            for s in sigmas[:-1]:
                out = _step(patched, torch.ones(2, 4, 8), s, sigmas, cou=(0, 1))
                assert out.shape == (2, 4, 8)
            counts.append(len(graphs))

    base.unpatch_model()
    assert counts[0] == counts[1] == counts[2], f"Recompiled when changing settings: {counts}"
    assert counts[0] <= 4, f"Unexpectedly many graphs: {counts[0]}"


if __name__ == "__main__":
    test_wan_replace_exact_taylor()
    test_input_dependent_group_residual_pairing()
    test_replace_multipass_fallback_then_full_records_residual()
    test_partition_groups_and_anchors()
    test_bad_group_does_not_disable_skipping()
    test_all_groups_bad_counts_no_skips()
    test_object_hook_namedtuple_output()
    test_nunchaku_bypassed()
    test_object_hook_under_torch_compile()
    print("ALL TESTS PASSED")
