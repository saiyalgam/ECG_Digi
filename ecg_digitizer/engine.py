"""Local inference engine: Open-ECG-Digitizer (unmodified source, commit 97a1508) + our fine-tuned segmentation U-Net
(main_v1, step 22,500) + the gated peak decoder. Same code path as the ECG server (eval/runners/run_testset.OpenECG +
demo/digitize_ecg.py); only the paths and the device/resolution choice are made local.

Hardware
  device      auto (default): CUDA GPU if PyTorch sees one, else CPU.   Force with --device cpu / cuda.
  resolution  internal page resolution of Open-ECG (its `resample_size`):
              auto (default) = 3000 px on GPU, 2000 px on CPU  -> identical to the server's GPU / CPU configs.
              3000 on CPU gives the GPU-quality result but needs ~8 GB free RAM and ~2x the time.
"""
from __future__ import annotations

import os
import sys
import tempfile

PKG = os.path.dirname(os.path.abspath(__file__))
OPENECG = os.path.join(PKG, "openecg")
WEIGHTS = {
    "finetuned": os.path.join(OPENECG, "weights", "segmentation_unet_finetuned_main_v1.pt"),
    "lead_names": os.path.join(OPENECG, "weights", "lead_name_unet_weights_07072025.pt"),
}
CONFIG_TEMPLATE = os.path.join(PKG, "configs", "openecg_finetuned.yml")
SUPPORTED_LAYOUTS = {"3x4+1R"}            # 3 rows x 4 columns + 1 rhythm strip
GATED_VARIANT = "gated_k2_p1_w3"

for p in (os.path.join(PKG, "_stubs"), OPENECG, os.path.join(PKG, "eval"), os.path.join(PKG, "postproc"),
          os.path.join(PKG, "decoders")):
    if p not in sys.path:
        sys.path.insert(0, p)


class UnsupportedLayoutError(RuntimeError):
    pass


def hardware(device="auto", resolution="auto"):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but PyTorch does not see a CUDA GPU (install the CUDA build of "
                           "PyTorch, see README), or use --device cpu")
    res = (3000 if device == "cuda" else 2000) if resolution == "auto" else int(resolution)
    info = dict(device=device, resample_size=res, torch=torch.__version__)
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    else:
        n = os.cpu_count() or 2
        torch.set_num_threads(max(1, min(n, 8)))
        info["cpu_threads"] = torch.get_num_threads()
    try:
        import psutil
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        info["ram_free_gb"] = round(psutil.virtual_memory().available / 2 ** 30, 1)
    except Exception:  # noqa: BLE001
        pass
    return info


def _render_config(device, resample, model):
    s = open(CONFIG_TEMPLATE, encoding="utf-8").read()
    seg = WEIGHTS["finetuned"] if model == "finetuned" else os.path.join(OPENECG, "weights", "unet_weights_07072025.pt")
    if not os.path.exists(seg):
        raise FileNotFoundError(f"segmentation weights not found: {seg}")
    dev = "cuda:0" if device == "cuda" else "cpu"
    for k, v in {"{SEG_WEIGHTS}": seg, "{LEAD_WEIGHTS}": WEIGHTS["lead_names"], "{DEVICE}": dev, "{RESAMPLE}": str(resample)}.items():
        s = s.replace(k, v.replace("\\", "/"))
    fd, path = tempfile.mkstemp(suffix=".yml", prefix="openecg_cfg_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(s)
    return path


class Digitizer:
    """Loads the models once; call .run(image_path) -> (got_values, canonical_lines). Not thread-safe."""

    def __init__(self, device="auto", resolution="auto", model="finetuned", decoder="gated"):
        import torch
        self.hw = hardware(device, resolution)
        cfg_path = _render_config(self.hw["device"], self.hw["resample_size"], model)
        cwd = os.getcwd()
        os.chdir(OPENECG)                     # Open-ECG's config uses repo-relative paths (layout + lead-name configs)
        try:
            from src.config.default import get_cfg
            from src.utils import import_class_from_path
            import src.digitize as D
            self.D = D
            cfg = get_cfg(cfg_path)
            self.wrapper = import_class_from_path(cfg.MODEL.class_path)(**cfg.MODEL.KWARGS)
        finally:
            os.chdir(cwd)
            os.remove(cfg_path)
        self.decoder = "column centroid (Open-ECG default)"
        if decoder == "gated":
            self.decoder = self._install_gated()
        self._track_x_offset(self.wrapper.signal_extractor)
        self.torch = torch

    # --- the peak fix: gated extremum decoder (needs the page scale, computed just before extraction)
    def _install_gated(self):
        import torch.nn as nn
        import p4_decoders as DEC
        ext = DEC.make(GATED_VARIANT)
        W = self.wrapper

        class _PxHook(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, grid_prob):
                mx, my = self.inner(grid_prob)
                ext.px_per_mm = float((1 / mx + 1 / my) / 2)
                return mx, my
        W.pixel_size_finder = _PxHook(W.pixel_size_finder)
        W.signal_extractor = ext
        return f"gated extremum peak decoder ({GATED_VARIANT}; R-peak height 0.86 -> 0.955 on 323 validation images)"

    @staticmethod
    def _track_x_offset(ext):
        """SignalExtractor.preprocess_lines crops traced rows to their first..last signal column; keep that offset so
        the traced path can be put back at its true x position for the Dice check."""
        orig = ext.preprocess_lines

        def wrapped(lines):
            valid = lines.clone()
            valid[valid == 0] = float("nan")
            nz = (valid.nan_to_num(0.0).abs().sum(0) > 0).nonzero()
            ext._x_offset = int(nz[0].item()) if len(nz) else 0
            return orig(lines)
        ext.preprocess_lines = wrapped
        ext._x_offset = 0

    @property
    def x_offset(self):
        return int(getattr(self.wrapper.signal_extractor, "_x_offset", 0))

    def run(self, image_path):
        cwd = os.getcwd()
        os.chdir(OPENECG)
        try:
            with self.torch.no_grad():
                img = self.D.decode_and_prepare_image(image_path)
                gv = self.wrapper(img, layout_should_include_substring=None)
        finally:
            os.chdir(cwd)
        layout = str(gv.get("layout_name"))
        can = self.D.canonical_from_got_values(gv)
        if can is None or layout == "Unknown layout":
            raise UnsupportedLayoutError(
                "No supported ECG layout was found on this image. Supported: one page, 3x4 grid (3 rows x 4 columns of "
                "2.5 s, or 2.4 s on ReMeDi/Tricog) + a lead II rhythm strip, 25 mm/s, 10 mm/mV. 6x2 and 12x1 layouts are "
                "not supported yet. Check that the whole page is in the image and not heavily cropped or rotated.")
        if layout not in SUPPORTED_LAYOUTS:
            raise UnsupportedLayoutError(
                f"Detected ECG layout '{layout}', which is not supported. Supported: 3x4 + lead II rhythm strip ('3x4+1R'). "
                "6x2, 12x1 and multi-rhythm-strip layouts are not supported yet.")
        if self.hw["device"] == "cuda":
            self.torch.cuda.empty_cache()
        return gv, can
