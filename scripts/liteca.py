import gradio as gr
from modules import scripts
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion

from lib_liteca import apply_cache

PARAM_KEYS = [
    "liteca_groups",
    "liteca_interval",
    "liteca_warmup",
    "liteca_final",
    "liteca_order",
    "liteca_calibrate",
    "liteca_lambda_max",
]
PARAM_HR_KEYS = [f"liteca_hr_{k.removeprefix('liteca_')}" for k in PARAM_KEYS]
PARAM_COUNT = len(PARAM_KEYS)


class LiteCAForForge(scripts.Script):
    sorting_priority = 2027
    _free_cache_fn = None

    def title(self):
        return "LiteCa"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def _create_controls(self):
        with gr.Row():
            groups = gr.Slider(
                minimum=1,
                maximum=64,
                value=4,
                step=1,
                label="Groups",
                info="Contiguous block groups; more groups = finer residual tracking, slightly more VRAM",
            )
            interval = gr.Slider(
                minimum=1,
                maximum=20,
                value=3,
                step=1,
                label="Interval",
                info="Anchor step cadence after warmup; higher = more skipped steps",
            )
        with gr.Row():
            warmup = gr.Slider(
                minimum=1,
                maximum=100,
                value=3,
                step=1,
                label="Warmup Steps",
                info="Initial steps that always run in full",
            )
            final = gr.Slider(
                minimum=0,
                maximum=100,
                value=1,
                step=1,
                label="Final Full Steps",
                info="Trailing steps that always run in full",
            )
        with gr.Row():
            order = gr.Slider(
                minimum=0,
                maximum=1,
                value=1,
                step=1,
                label="Forecast Order",
                info="0 = plain residual reuse; 1 = first-order Taylor extrapolation in sigma",
            )
            lambda_max = gr.Slider(
                minimum=0.0,
                maximum=4.0,
                value=1.5,
                step=0.05,
                label="Lambda Max",
                info="Upper clip for calibrated per-group slope multiplier (order 1)",
            )
        calibrate = gr.Checkbox(
            value=True,
            label="Calibrate Lambda at Anchors",
            info="Refit per-group extrapolation scale against actual anchor residuals (order 1)",
        )
        return (groups, interval, warmup, final, order, calibrate, lambda_max)

    def ui(self, *args, **kwargs):
        with InputAccordion(False, label=self.title()) as enable:
            apply_to_hires = gr.Checkbox(
                value=True,
                label="Apply to Hires Fix",
                info="Also apply Grouped Residual Cache during the Hires Fix pass.",
            )

            base_args = self._create_controls()

            with InputAccordion(False, label="Override Hires Fix Settings") as override_hires:
                hires_args = self._create_controls()

        self.infotext_fields = [
            PasteField(enable, lambda d: "liteca_groups" in d),
            *[PasteField(comp, key) for comp, key in zip(base_args, PARAM_KEYS)],
            PasteField(apply_to_hires, "liteca_apply_hr"),
            PasteField(override_hires, "liteca_hr_override"),
            *[PasteField(comp, key) for comp, key in zip(hires_args, PARAM_HR_KEYS)],
        ]
        self.paste_field_names = [field.label for field in self.infotext_fields if isinstance(field.label, str)]

        return [enable, *base_args, apply_to_hires, override_hires, *hires_args]

    def _free_cache(self):
        # The patched unet clone stays referenced until Forge restores forge_objects, so drop cached residuals now.
        fn, self._free_cache_fn = self._free_cache_fn, None
        if fn is not None:
            fn()

    def post_sample(self, p, ps, *args):
        self._free_cache()  # after all passes of this batch, before VAE decode

    def process_before_every_sampling(self, p, enable: bool, *args, **kwargs):
        self._free_cache()  # previous batch / base pass is finished
        if not enable:
            return

        base_args = args[:PARAM_COUNT]
        if len(args) >= PARAM_COUNT + 2:
            apply_to_hires = args[PARAM_COUNT]
            override_hires = args[PARAM_COUNT + 1]
            hires_args = args[PARAM_COUNT + 2 :]
        else:
            apply_to_hires = True
            override_hires = False
            hires_args = base_args

        is_hr_pass = getattr(p, "is_hr_pass", False)
        if is_hr_pass and not apply_to_hires:
            return

        groups, interval, warmup, final, order, calibrate, lambda_max = (
            hires_args if is_hr_pass and override_hires else base_args
        )
        total_steps = (p.hr_second_pass_steps or p.steps) if is_hr_pass else p.steps

        unet = p.sd_model.forge_objects.unet
        patched = apply_cache(
            unet,
            groups=int(groups),
            interval=int(interval),
            warmup=int(warmup),
            final=int(final),
            order=int(order),
            calibrate=bool(calibrate),
            lambda_max=float(lambda_max),
            total_steps=int(total_steps or 0),
        )
        if patched is not unet:
            self._free_cache_fn = patched.model_options["model_function_wrapper"].cleanup
        p.sd_model.forge_objects.unet = patched

        for k, v in zip(PARAM_KEYS, base_args):
            p.extra_generation_params[k] = v

        if getattr(p, "enable_hr", False):
            p.extra_generation_params["liteca_apply_hr"] = apply_to_hires

        if getattr(p, "enable_hr", False) and apply_to_hires and override_hires:
            p.extra_generation_params["liteca_hr_override"] = override_hires
            for k, v in zip(PARAM_HR_KEYS, hires_args):
                p.extra_generation_params[k] = v
