"""Accuracy of a digitized ECG against the original (true) signal.

Per lead, over the window that was printed on paper (= where the digitized lead has samples and the original exists):
  1. small alignment, as in the PhysioNet 2024 Challenge: the digitized lead may be shifted by up to +-MAX_SHIFT_S in time
     and by a constant vertical offset (baseline), choosing the shift with the best SNR;
  2. SNR (dB)      = 10 * log10( sum(original^2) / sum((original - digitized)^2) )   (PhysioNet 2024 definition)
     signal accuracy (0-100) = 100 * (1 - 10^(-SNR/20)) = 100 * (1 - RMS error / RMS signal)
     waveform similarity (0-100) = 100 * Pearson r                                    (shape only)
     RMSE (uV), amplitude ratio (digitized peak-to-peak / original peak-to-peak), coverage (% of window digitized).
Record level: mean over leads, plus the "pooled" SNR (sum of signal power / sum of noise power over all leads).

How to read SNR: > 20 dB excellent (traces overlap), 10-20 dB good, 5-10 dB usable shape but visible errors, < 5 dB poor.
Missing samples (NaN) in the digitized lead are excluded from SNR and reported as lower coverage.
"""
from __future__ import annotations

import numpy as np

from .io import FS, LEADS

MAX_SHIFT_S = 0.10          # +-100 ms time alignment (PhysioNet 2024 allows up to 0.5 s; the digitizer keeps absolute time)


def _window(ref: np.ndarray, dig: np.ndarray):
    have = np.isfinite(dig)
    if not have.any():
        return None
    a, b = np.flatnonzero(have)[[0, -1]]
    a, b = int(a), int(b) + 1
    ok = np.isfinite(ref[a:b])
    if ok.sum() < FS * 0.5:
        return None
    return a, b


def lead_metrics(ref: np.ndarray, dig: np.ndarray, max_shift_s: float = MAX_SHIFT_S) -> dict:
    w = _window(ref, dig)
    if w is None:
        return dict(snr_db=None, signal_accuracy=None, similarity=None, rmse_uV=None, amplitude_ratio=None,
                    coverage=0.0, shift_ms=None, offset_uV=None, n=0)
    a, b = w
    win = np.arange(a, b)
    coverage = float(np.isfinite(dig[a:b]).mean())
    best = None
    ms = int(round(max_shift_s * FS))
    for s in range(-ms, ms + 1):
        idx = win + s
        keep = (idx >= 0) & (idx < len(ref))
        r = ref[idx[keep]]; d = dig[win[keep]]
        m = np.isfinite(r) & np.isfinite(d)
        if m.sum() < FS * 0.5:
            continue
        r, d = r[m], d[m]
        off = float(np.mean(d - r))                         # constant baseline offset (least-squares best fit)
        d2 = d - off
        noise = float(np.sum((r - d2) ** 2)); sig = float(np.sum(r ** 2))      # as the PhysioNet 2024 scorer
        if sig <= 0:
            continue
        snr = 10 * np.log10(sig / noise) if noise > 0 else np.inf
        if best is None or snr > best["snr"]:
            pr = float(np.corrcoef(r, d2)[0, 1]) if np.std(d2) > 0 else 0.0
            p2p_r = np.percentile(r, 99.5) - np.percentile(r, 0.5)
            p2p_d = np.percentile(d2, 99.5) - np.percentile(d2, 0.5)
            best = dict(snr=snr, sig=sig, noise=noise, r=pr, rmse=float(np.sqrt(noise / len(r))),
                        amp=float(p2p_d / p2p_r) if p2p_r > 0 else None, shift=s, off=off, n=int(len(r)))
    if best is None:
        return dict(snr_db=None, signal_accuracy=None, similarity=None, rmse_uV=None, amplitude_ratio=None,
                    coverage=coverage, shift_ms=None, offset_uV=None, n=0)
    snr = float(best["snr"])
    return dict(snr_db=round(snr, 2), signal_accuracy=round(100 * (1 - 10 ** (-snr / 20)), 1),
                similarity=round(100 * best["r"], 1), rmse_uV=round(best["rmse"], 1),
                amplitude_ratio=None if best["amp"] is None else round(best["amp"], 3), coverage=round(coverage, 3),
                shift_ms=round(1000 * best["shift"] / FS, 1), offset_uV=round(best["off"], 1), n=best["n"],
                _sig=best["sig"], _noise=best["noise"], window_s=[round(a / FS, 3), round(b / FS, 3)])


def compare(ref_uV: np.ndarray, dig_uV: np.ndarray, max_shift_s: float = MAX_SHIFT_S) -> dict:
    """ref_uV, dig_uV: (12, 5000). Returns {"per_lead": {lead: metrics}, "summary": {...}}."""
    per, S, Nn = {}, 0.0, 0.0
    for j, lead in enumerate(LEADS):
        m = lead_metrics(ref_uV[j], dig_uV[j], max_shift_s)
        S += m.pop("_sig", 0.0); Nn += m.pop("_noise", 0.0)
        per[lead] = m
    vals = [m["snr_db"] for m in per.values() if m["snr_db"] is not None and np.isfinite(m["snr_db"])]
    sims = [m["similarity"] for m in per.values() if m["similarity"] is not None]
    amps = [m["amplitude_ratio"] for m in per.values() if m["amplitude_ratio"] is not None]
    mean_snr = float(np.mean(vals)) if vals else None
    pooled = 10 * np.log10(S / Nn) if Nn > 0 and S > 0 else None

    def grade(s):
        return None if s is None else "excellent" if s >= 20 else "good" if s >= 10 else "usable" if s >= 5 else "poor"
    summary = dict(leads_scored=len(vals), mean_snr_db=None if mean_snr is None else round(mean_snr, 2),
                   median_snr_db=round(float(np.median(vals)), 2) if vals else None,
                   pooled_snr_db=None if pooled is None else round(float(pooled), 2),
                   signal_accuracy=None if mean_snr is None else round(100 * (1 - 10 ** (-mean_snr / 20)), 1),
                   mean_similarity=round(float(np.mean(sims)), 1) if sims else None,
                   mean_amplitude_ratio=round(float(np.mean(amps)), 3) if amps else None,
                   worst_lead=min(((m["snr_db"], k) for k, m in per.items() if m["snr_db"] is not None), default=(None, None))[1],
                   grade=grade(mean_snr),
                   definition=("SNR = 10 log10(sum orig^2 / sum (orig - digitized)^2) per lead over its printed window, "
                               f"after best time shift (<= {int(max_shift_s * 1000)} ms) and constant baseline offset; "
                               "signal accuracy = 100(1 - 10^(-SNR/20)); similarity = 100 x Pearson r."))
    return dict(per_lead=per, summary=summary)
