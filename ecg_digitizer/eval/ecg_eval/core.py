"""Core of the paper-ECG digitization evaluation harness.

Common signal format everywhere in this package:
    np.ndarray, shape (12, 5000), float64, MICROVOLTS, 500 Hz, t = 0 at the start of the reference
    record, NaN = unknown / not predicted. Lead order = PTB-XL: I, II, III, aVR, aVL, aVF, V1..V6.

Metrics (see EVAL_README.md for definitions and sources):
  * ch24_*   : George B. Moody PhysioNet Challenge 2024 SNR, computed with the Challenge's own
               align_signals/compute_snr exactly as evaluate_model.py calls them. Both the unmodified
               upstream helper_code ("upstream") and the copy with the negative-shift slicing bug fixed
               ("fixed") are reported. Only the fixed one should be used for decisions.
  * kaggle_* : Kaggle "PhysioNet - Digitization of ECG Images" (2025) metric, code copied verbatim in
               kaggle_metric.py (source: https://www.kaggle.com/code/metric/physionet-ecg-signal-extraction-metric,
               version 7; definition also in RESEARCH_REVIEW.md s2.6(b)): shift <= 0.2 s by cross-correlation,
               constant vertical offset removed, signal and noise powers summed over the 12 leads of a record,
               record SNR averaged over records in the LINEAR domain, then converted to dB.
  * ahus_*   : Ahus/Open-ECG-Digitizer style (src/evaluate.py of Open-ECG-Digitizer, arXiv 2510.19590):
               integer shift within +/-100 ms chosen to maximise SNR on zero-centred signals; Pearson r,
               RMSE (uV) and SNR reported at that shift.
  * coverage : fraction of the expected (printed) samples of a lead for which the prediction is finite.

Every lead is scored only over the time span where it is printed on the page, taken from the layout
template (templates.json), never from a hard-coded 2.5 s.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import challenge2024_fixed as ch_fixed
from . import challenge2024_upstream as ch_up
from . import kaggle_metric as kg

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
N = 5000
_HERE = os.path.dirname(os.path.abspath(__file__))
_TEMPLATES = None


# ----------------------------------------------------------------------------------------- templates
def load_templates(path: str | None = None) -> dict:
    global _TEMPLATES
    if path is None:
        if _TEMPLATES is None:
            _TEMPLATES = {k: v for k, v in json.load(open(os.path.join(_HERE, "templates.json"))).items()
                          if not k.startswith("_")}
        return _TEMPLATES
    return {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}


def get_template(tid: str) -> dict:
    t = load_templates()
    if tid not in t:
        raise KeyError(f"unknown layout template '{tid}' (known: {sorted(t)})")
    return t[tid]


def _s2i(t: float) -> int:
    return int(round(t * FS))


def template_mask(tpl: dict | str, n: int = N) -> np.ndarray:
    """bool (12, n): True where the lead is printed (union of its windows)."""
    if isinstance(tpl, str):
        tpl = get_template(tpl)
    m = np.zeros((12, n), bool)
    for j, lead in enumerate(LEADS):
        for a, b in tpl["windows"].get(lead, []):
            m[j, _s2i(a):min(n, _s2i(b))] = True
    return m


def lead_windows(tpl: dict, lead: str):
    """(short_window, long_window) in seconds; either may be None."""
    w = [tuple(x) for x in tpl["windows"].get(lead, [])]
    if not w:
        return None, None
    w_sorted = sorted(w, key=lambda x: x[1] - x[0])
    return w_sorted[0], w_sorted[-1]


# ----------------------------------------------------------------------------------------- references
def _norm_lead(n: str) -> str:
    m = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}
    return m.get(n.upper(), n.upper() if n.upper().startswith("V") or n.upper() in ("I", "II", "III") else n)


def _resample_to_500(x: np.ndarray, fs: float) -> np.ndarray:
    """x (n_samples, n_leads) at fs -> 500 Hz. Integer ratios use polyphase (anti-aliased)."""
    if abs(fs - FS) < 1e-9:
        return x
    from fractions import Fraction
    from scipy.signal import resample_poly
    fr = Fraction(FS / fs).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=0)


def load_reference(path: str, kind: str) -> np.ndarray:
    """Return the reference as the common (12, 5000) uV array (NaN beyond the record end or for
    samples NaN in the file)."""
    out = np.full((12, N), np.nan)
    if kind == "wfdb":
        import wfdb
        rec = wfdb.rdrecord(path[:-4] if path.endswith((".hea", ".dat")) else path)
        sig = rec.p_signal.astype(float)
        sig = _resample_to_500(np.nan_to_num(sig, nan=0.0), rec.fs) if (abs(rec.fs - FS) > 1e-9) else sig
        for j, (name, unit) in enumerate(zip(rec.sig_name, rec.units)):
            u = (unit or "mV").strip().lower()
            scale = {"mv": 1000.0, "uv": 1.0, "µv": 1.0, "v": 1e6}.get(u)
            if scale is None:
                raise ValueError(f"{path}: unknown unit {unit}")
            lead = _norm_lead(name)
            if lead in LEADS:
                n = min(N, sig.shape[0])
                out[LEADS.index(lead), :n] = sig[:n, j] * scale
    elif kind == "tricog_json":
        # ReMeDi request JSON: Data.ECG is 5000 x 13 (Time [ms], I, II, III, aVR, aVL, aVF, V1..V6), mV, 500 Hz
        # (PAIRING_REPORT s1; units/gain confirmed there: LSB 1/216 mV, panels match the print at 10 mm/mV).
        j = json.load(open(path))
        cols = j["DataFormat"]["ECG"]
        a = np.asarray(j["Data"]["ECG"], float)
        t = a[:, 0]
        if not (len(t) == N and abs(np.median(np.diff(t)) - 2.0) < 1e-6):
            raise ValueError(f"{path}: unexpected time column (expect 5000 samples at 2 ms)")
        for k, name in enumerate(cols):
            lead = _norm_lead(str(name))
            if lead in LEADS:
                out[LEADS.index(lead)] = a[:, k] * 1000.0
    else:
        raise ValueError(kind)
    return out


# ----------------------------------------------------------------------------------------- metrics
def _ch24_lead(ref_mV: np.ndarray, est_mV: np.ndarray, do_upstream: bool = True) -> dict:
    """Exactly evaluate_model.py's per-channel logic (shift limits 0.5 s and 1 mV, 256 levels).
    The expensive 2-D cross-correlation in align_signals is byte-identical in the upstream and fixed copies,
    so it is run once (fixed copy); the upstream shifted signal is then rebuilt from the same offsets with the
    upstream slicing (equivalence vs calling challenge2024_upstream.align_signals directly is asserted in
    tests/validate_harness.py)."""
    max_hz_shift = np.round(0.5 * FS)
    max_vt_shift = 1.0
    shifted, shift_hz, shift_vt = ch_fixed.align_signals(ref_mV, est_mV, num_quant_levels=2 ** 8)
    accepted = abs(shift_hz) <= max_hz_shift and abs(shift_vt) <= max_vt_shift
    snr_f, _, _ = ch_fixed.compute_snr(ref_mV, shifted if accepted else est_mV)
    out = dict(ch24_snr_fixed=float(snr_f), ch24_shift=int(shift_hz), ch24_vshift_mV=float(shift_vt),
               ch24_shift_accepted=bool(accepted))
    if do_upstream:
        est_up = upstream_shifted(est_mV, shift_hz, shift_vt, shifted) if accepted else est_mV
        out["ch24_snr_upstream"] = float(ch_up.compute_snr(ref_mV, est_up)[0])
    return out


def upstream_shifted(x_est, offset_hz, offset_vt, fixed_shifted):
    """Upstream helper_code.align_signals output given the offsets (its line 492 slicing, bug included)."""
    if np.any(np.isfinite(x_est)) and offset_hz < 0:
        return np.concatenate((np.nan * np.ones(-offset_hz), x_est[:-offset_hz])) - offset_vt
    return fixed_shifted  # identical code path for offset_hz >= 0 / empty signals


def _ahus_lead(gt: np.ndarray, pred: np.ndarray, max_shift: int = 50):
    """Copy of Open-ECG-Digitizer src/evaluate.py compute_metrics() per-lead logic (n_translations =
    2*max_shift; 50 samples = 100 ms at 500 Hz). gt/pred in uV, NaN-masked."""
    from scipy.stats import pearsonr
    best = dict(pearson=np.nan, rmse=np.nan, snr=np.nan, shift=0)
    best_snr = -np.inf
    for shift in range(-max_shift, max_shift + 1):
        if shift == 0:
            g, p = gt, pred
        elif shift > 0:
            g, p = gt[shift:], pred[:-shift]
        else:
            g, p = gt[:shift], pred[-shift:]
        m = ~(np.isnan(g) | np.isnan(p))
        if m.sum() < 2:
            continue
        gv = g[m] - np.mean(g[m])
        pv = p[m] - np.mean(p[m])
        try:
            r = pearsonr(gv, pv)[0]
        except Exception:
            r = np.nan
        ps = float(np.mean(gv ** 2))
        pn = float(np.mean((gv - pv) ** 2))
        snr = 10 * np.log10(ps / pn) if pn > 0 else (np.inf if ps > 0 else np.nan)
        if snr > best_snr:  # NaN never wins, as in the original
            best_snr = snr
            best = dict(pearson=float(r), rmse=float(np.sqrt(pn)), snr=float(snr), shift=shift)
    return best


def score_record(ref_uV: np.ndarray, pred_uV: np.ndarray | None, tpl: dict | str,
                 do_upstream: bool = True) -> tuple[list[dict], dict]:
    """Score one image. ref_uV / pred_uV: (12, 5000) uV. pred None = digitization failed (all NaN).
    Returns (per-lead rows, record-level dict)."""
    if isinstance(tpl, str):
        tpl = get_template(tpl)
    if pred_uV is None:
        pred_uV = np.full((12, N), np.nan)
    assert ref_uV.shape == (12, N) and pred_uV.shape == (12, N), (ref_uV.shape, pred_uV.shape)
    mask = template_mask(tpl)
    ref_m = np.where(mask, ref_uV, np.nan)  # reference only where printed (Challenge hidden-set style)
    rows = []
    k_sig = k_noise = 0.0
    n_leads_scored = 0
    for j, lead in enumerate(LEADS):
        if not mask[j].any():
            continue
        r_mV = ref_m[j] / 1000.0
        p_mV = pred_uV[j] / 1000.0
        exp = mask[j] & np.isfinite(ref_uV[j])
        n_exp = int(exp.sum())
        if n_exp == 0:
            continue  # reference itself not available here (e.g. D2 5 s record vs longer window)
        n_leads_scored += 1
        cov = float(np.isfinite(pred_uV[j][exp]).mean())
        row = dict(lead=lead, n_expected=n_exp, coverage=cov)
        # (a) Challenge 2024
        row.update(_ch24_lead(r_mV, p_mV, do_upstream))
        # (b) Kaggle: label = printed span only; prediction over the same span; NaN -> 0 because a
        # Kaggle submission must be finite (the metric itself raises on NaN input).
        idx = np.flatnonzero(exp)
        a, b = idx[0], idx[-1] + 1
        label = ref_uV[j, a:b] / 1000.0
        if not np.all(np.isfinite(label)):
            raise ValueError(f"non-contiguous reference span for lead {lead}")
        pred = np.nan_to_num(pred_uV[j, a:b] / 1000.0, nan=0.0)
        aligned = kg.align_signals(label, pred.copy(), int(FS * kg.MAX_TIME_SHIFT))
        ps, pn = kg.compute_power(label, aligned)
        k_sig += ps
        k_noise += pn
        lin = kg.compute_snr(ps, pn)
        row.update(kaggle_lead_snr_db=float(10 * np.log10(lin)) if lin > 0 else float("-inf"),
                   kaggle_p_signal=float(ps), kaggle_p_noise=float(pn))
        # (c) Ahus-style
        ah = _ahus_lead(ref_m[j], pred_uV[j])
        row.update(pearson_r=ah["pearson"], rmse_uV=ah["rmse"], ahus_snr_db=ah["snr"], ahus_shift=ah["shift"])
        rows.append(row)
    rec_lin = kg.compute_snr(k_sig, k_noise) if n_leads_scored else np.nan
    rec = dict(kaggle_record_snr_lin=float(rec_lin),
               kaggle_record_snr_db=float(10 * np.log10(rec_lin)) if rec_lin and rec_lin > 0 else float("-inf"),
               n_leads_scored=n_leads_scored)
    for r in rows:
        r.update(rec)
    return rows, rec


# ----------------------------------------------------------------------------------------- aggregation
def summarize(df, by=None) -> dict:
    """df = per image x lead rows (pandas). Returns mean/median of each metric; Kaggle aggregated per its
    definition (mean of record linear SNR, then dB)."""
    import pandas as pd

    def one(d):
        out = dict(n_images=int(d["image_id"].nunique()), n_lead_rows=int(len(d)))
        if "digitize_error" in d:
            out["n_images_failed"] = int(d.groupby("image_id")["digitize_error"].first().notna().sum())
        for c in ["ch24_snr_fixed", "ch24_snr_upstream", "pearson_r", "rmse_uV", "ahus_snr_db", "coverage",
                  "kaggle_lead_snr_db"]:
            if c in d:
                v = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                out[f"{c}_mean"] = float(v.mean()) if v.notna().any() else None  # nanmean, like evaluate_model.py
                out[f"{c}_median"] = float(v.median()) if v.notna().any() else None
                out[f"{c}_n_nan"] = int(v.isna().sum())
        rec = d.groupby("image_id")["kaggle_record_snr_lin"].first()
        out["kaggle_snr_db"] = float(10 * np.log10(rec.mean())) if len(rec) else None
        rd = 10 * np.log10(rec.clip(lower=1e-12))
        out["kaggle_record_snr_db_median"] = float(rd.median()) if len(rec) else None
        out["kaggle_record_snr_db_mean"] = float(rd.mean()) if len(rec) else None
        return out

    res = {"overall": one(df)}
    if by and by in df:
        res[f"by_{by}"] = {str(k): one(g) for k, g in df.groupby(by)}
    return res
