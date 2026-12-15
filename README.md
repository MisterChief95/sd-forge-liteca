# sd-forge-liteca

Grouped Residual Cache (LiteCA-style block caching) extension for **Stable Diffusion WebUI Forge - Neo**.

Accelerates Diffusion Transformer (DiT) inference by caching and extrapolating grouped transformer block residuals across denoising steps—keeping memory overhead small (2 hidden states per group per stream) while preserving layout and detail.

## How It Works

Instead of caching every individual transformer block (high VRAM) or skipping the entire denoiser call blindly, LiteCA splits the transformer's main block stack into **`G` contiguous groups**:

1. **Anchor steps** (warmup steps, final full steps, and every `Interval`-th step between them):
   - Every transformer block runs normally.
   - Each group `g` records its net residual `R_g(σ_a) = group_output − group_input`.
   - When **Calibrate Lambda at Anchors** is enabled (order 1), each group refits a scalar multiplier `λ_g ∈ [0, Lambda Max]` via least squares so the previous anchor's linear extrapolation matches the real residual observed at the new anchor.
2. **Skipped steps** (between anchors):
   - The patch embedder, timestep/text conditioning, and `final_layer` still run on the real current latent and timestep.
   - Each group's first block adds its forecasted residual to the hidden state, and the remaining blocks in that group pass through without computing:
     - **Order 0**: `R_g(σ_a)` (direct residual reuse)
     - **Order 1**: `R_g(σ_a) + λ_g · ((σ_t − σ_a) / (σ_a − σ_p)) · (R_g(σ_a) − R_g(σ_p))` (first-order Taylor extrapolation in `σ`)

## Supported Models

Works automatically on DiT architectures in Forge Neo:
- **Via `patches_replace["dit"]`**: Flux / Flux.2 / Klein, Chroma, Qwen-Image, Qwen-Image 2.1, Wan 2.1 / 2.2, MOSS-Image
- **Via block forward patching**: Anima, Lumina2 / Z-Image, Krea 2, PixDiT / PiD

**Not supported** (safely bypassed with a log warning): SD1.5 / SDXL UNets and SVDQ / Nunchaku models (Flux, Qwen-Image, Z-Image; Nunchaku Flux includes its own built-in First-Block Cache).

**Samplers**: designed for samplers that evaluate the model once per step (Euler, Euler a, DPM++ 2M, DPM++ 2M SDE, ...). Multi-evaluation samplers (Heun, DPM2, DPM++ SDE, ...) call the model at intermediate sigmas, so step counting and anchor timing are approximate and quality may drop.

## Installation

### Option 1: From Forge Neo WebUI
1. Open **Extensions → Install from URL**.
2. Paste this repository's URL and click **Install**.
3. Restart Forge Neo (or click **Apply and restart UI**).

### Option 2: Manual (`git clone`)
```bash
cd <forge-neo-root>/extensions
git clone <repo-url> sd-forge-liteca
```
Restart Forge Neo. The **LiteCa** accordion will appear in both `txt2img` and `img2img`.

## Settings

| Setting | Default | Range | Description |
|---|---:|---|---|
| **Apply to Hires Fix** | On | On / Off | Also enable LiteCA during the Hires Fix second pass. |
| **Groups** | `4` | `1–64` | Number of contiguous block groups. More groups track finer layer-wise residuals at slightly higher VRAM (2 hidden states per group per stream). Multi-segment models (e.g. Flux `double_blocks` + `single_blocks`) keep segments separate automatically. |
| **Interval** | `3` | `1–20` | Run a full anchor step every `N` steps after warmup; steps in between skip the transformer blocks. `1` disables skipping. `2–3` is balanced; `4–5` is faster with more approximation. |
| **Warmup Steps** | `3` | `1–100` | Number of initial steps that always run in full while coarse composition forms. |
| **Final Full Steps** | `1` | `0–100` | Number of trailing steps that always run in full for final detail refinement. |
| **Forecast Order** | `1` | `0–1` | `0` = plain residual reuse from the last anchor; `1` = first-order Taylor extrapolation in `σ` from the last two anchors. |
| **Lambda Max** | `1.5` | `0.0–4.0` | Upper clip for the calibrated per-group slope multiplier `λ_g` (lower clip is `0.0`, i.e. plain residual reuse). Used when **Forecast Order** is `1` and calibration is enabled. |
| **Calibrate Lambda at Anchors** | On | On / Off | Refits `λ_g` per group at every anchor (order 1). Turn off to fix `λ_g = 1.0` (plain first-order Taylor). |
| **Override Hires Fix Settings** | Off | On / Off | Use separate LiteCA parameters for Hires Fix (useful since hires passes typically use fewer steps and benefit from lower warmup/interval). |

### Notes
- All active settings are written to PNG infotext (`liteca_*` / `liteca_hr_*`) and restored by **Send to txt2img / img2img**.
- **Torch Compile Integrated**: cache bookkeeping runs outside TorchDynamo (`@torch.compiler.disable`) to avoid hitting Dynamo's `recompile_limit` when compiling the whole denoiser. Note that this introduces per-block graph breaks (blocks compile individually rather than fusing across blocks, and skip-step residual additions run eagerly), so net speedup with Inductor/Triton varies by model and compile preset; per-block `torch.compile` wrappers are not supported on object-patched models.

## Credits

- **[comfyui-zld](https://github.com/Z-L-D/comfyui-zld)** — Original ComfyUI `GroupedResidualCache` / `feature_cache.py` implementation that this Forge Neo extension is ported and adapted from.
- **[LiteCa](https://github.com/samynhn/LiteCa)** — Original paper and reference implementation: *LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration* ([arXiv:2612.06318](https://arxiv.org/abs/2612.06318)).
