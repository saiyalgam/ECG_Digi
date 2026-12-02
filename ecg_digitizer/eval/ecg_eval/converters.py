"""Converters from each digitizer's raw output to the common (12, 5000) uV / 500 Hz / NaN array, plus the
lead-placement adapter for ECG-Digitiser.

Raw outputs written by eval/runners/run_testset.py:
  Open-ECG-Digitizer : <id>.openecg.npy  float32 (12, Nc) in uV, NaN where not plotted. This is the tool's
                       "canonical" tensor (the same numbers as its *_timeseries_canonical.csv). Sample i spans
                       the fraction i/Nc of the full printed strip width (LeadIdentifier interpolates every row
                       to target_num_samples over the crop width; columns are equal quarters of it).
  ECG-Digitiser      : <id>.ecgdig.npz   one float32 array per lead it found, in mV, exactly the arrays
                       src/run/digitize.py passes to wfdb.wrsamp (before nan_to_num): short leads 1250 samples
                       (its 2.5 s assumption, sampled over the lead's mask width), long leads 5000 samples.

Modes:
  raw      : the tool's own time convention, literally (Open-ECG: Nc samples = 10 s; ECG-Digitiser: every lead
             starts at t = 0, which is what its WFDB output contains).
  nominal  : the tool's convention with its known placement bug fixed (ECG-Digitiser: short lead moved to its
             standard 3x4 column start 0/2.5/5/7.5 s, no stretching; Open-ECG: same as raw).
  template : (default, used for all reported numbers) the tool's output is mapped onto the layout template of the
             test image: Open-ECG time = (i/Nc) * template.span_s; ECG-Digitiser short/long segments are linearly
             resampled into the template's short/long window of that lead. This uses the page layout (known per
             dataset) but no information from the reference signal.
  template_zerofill : ECG-Digitiser only: as template, but NaN samples inside a predicted lead (columns where its
             mask is empty, ~5 % for M1) are set to 0, exactly as upstream's wfdb.wrsamp(np.nan_to_num(...)) writes them.
"""
from __future__ import annotations

import numpy as np

from .core import FS, LEADS, N, get_template, lead_windows

STD_3X4_COL_START = {"I": 0.0, "II": 0.0, "III": 0.0, "aVR": 2.5, "aVL": 2.5, "aVF": 2.5,
                     "V1": 5.0, "V2": 5.0, "V3": 5.0, "V4": 7.5, "V5": 7.5, "V6": 7.5}


def _nan_interp(t_src: np.ndarray, y: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Linear interpolation that keeps NaN gaps: a destination sample is valid only if both neighbouring
    source samples are finite."""
    out = np.full(t_dst.shape, np.nan)
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return out
    k = np.searchsorted(t_src, t_dst, side="right") - 1
    inside = (k >= 0) & (k < len(t_src) - 1)
    k0 = np.clip(k, 0, len(t_src) - 2)
    valid = inside & ok[k0] & ok[k0 + 1]
    exact_last = (t_dst == t_src[-1]) & ok[-1]
    w = (t_dst - t_src[k0]) / (t_src[k0 + 1] - t_src[k0])
    out[valid] = (y[k0] * (1 - w) + y[k0 + 1] * w)[valid]
    out[exact_last] = y[-1]
    return out


def _fold(arr: np.ndarray, tpl: dict) -> np.ndarray:
    f = tpl.get("fold_nonrhythm_s")
    if not f:
        return arr
    nf = int(round(f * FS))
    rhythm = set(tpl.get("rhythm_leads", []))
    out = arr.copy()
    for j, lead in enumerate(LEADS):
        if lead in rhythm:
            continue
        x = arr[j]
        first, second = x[:nf], x[nf:2 * nf]
        if np.isfinite(second).sum() > np.isfinite(first).sum():  # the tool put this lead in column 2
            y = np.full(N, np.nan)
            y[:nf] = second
            out[j] = y
    return out


def openecg_to_common(can_uV: np.ndarray, template: str | dict | None, mode: str = "template") -> np.ndarray:
    tpl = get_template(template) if isinstance(template, str) else template
    can = np.asarray(can_uV, float)
    nc = can.shape[1]
    span = 10.0 if (mode in ("raw", "nominal") or tpl is None) else float(tpl["span_s"])
    t_src = np.arange(nc) * span / nc
    t_dst = np.arange(N) / FS
    out = np.full((12, N), np.nan)
    for j in range(min(12, can.shape[0])):
        out[j] = _nan_interp(t_src, can[j], t_dst)
    if mode == "template" and tpl is not None:
        out = _fold(out, tpl)
    return out


def _place(dst: np.ndarray, seg: np.ndarray, t0: float, t1: float | None):
    """Write seg into dst starting at t0. If t1 is given, linearly resample seg to span [t0, t1)."""
    a = int(round(t0 * FS))
    if t1 is None:
        y = seg
    else:
        n_dst = int(round((t1 - t0) * FS))
        if n_dst <= 0:
            return
        src = np.linspace(0, 1, len(seg))
        y = _nan_interp(src, seg.astype(float), np.linspace(0, 1, n_dst))
    b = min(N, a + len(y))
    if b > a:
        dst[a:b] = y[: b - a]


def ecgdig_to_common(leads_mV: dict, template: str | dict | None, mode: str = "template") -> np.ndarray:
    tpl = get_template(template) if isinstance(template, str) else template
    out = np.full((12, N), np.nan)
    for lead, seg in leads_mV.items():
        if lead not in LEADS or seg is None:
            continue
        seg = np.asarray(seg, float) * 1000.0  # mV -> uV
        if mode.endswith("_zerofill"):  # what upstream's WFDB file contains: wrsamp(p_signal=np.nan_to_num(...))
            seg = np.nan_to_num(seg, nan=0.0)
        j = LEADS.index(lead)
        is_long = len(seg) >= 2500  # digitize.py: 5000 samples for a 'long' (10 s) mask, 1250 otherwise
        if mode == "raw":
            _place(out[j], seg, 0.0, None)
        elif mode == "nominal":
            _place(out[j], seg, 0.0 if is_long else STD_3X4_COL_START[lead], None)
        else:  # template / template_zerofill
            short_w, long_w = lead_windows(tpl, lead)
            if short_w is None:
                continue  # lead not printed in this layout -> prediction ignored (not scored anyway)
            w = long_w if is_long else short_w
            _place(out[j], seg, w[0], w[1])
    return out


def load_prediction(tool: str, raw_path: str, template: str, mode: str = "template") -> np.ndarray:
    if tool.startswith("openecg"):
        return openecg_to_common(np.load(raw_path), template, mode)
    if tool.startswith("ecgdig"):
        z = np.load(raw_path)
        return ecgdig_to_common({k: z[k] for k in z.files}, template, mode)
    raise ValueError(tool)
