"""P6: window-edge spike masking (column separator bars, lead-label ticks, calibration-pulse remnants).

Observed on Tricog/ReMeDi prints: vertical separator bars between columns are read as signal, giving 0.57-0.63 mV
spikes in the first/last ~40 ms of III, aVR, V1 (failure F19). Generic rule (any layout): in the first and last
`edge_ms` of each short lead, samples that deviate from the lead's nearby level by more than max(abs_mV, k * MAD)
are set to null ("could not be read") instead of being kept as false signal. A QRS at the very edge is protected
only partly, so the rule requires the deviation to be isolated (it must not continue into the interior).
"""
from __future__ import annotations

import copy

import numpy as np

FS = 500
SHORT = ["I", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def mask(doc, edge_ms=40, ref_ms=200, abs_mV=0.25, k=6.0):
    out = copy.deepcopy(doc)
    e, r = int(edge_ms * FS / 1000), int(ref_ms * FS / 1000)
    report = {}
    for lead in SHORT:
        s = out["leads"][lead]["samples_uV"]
        x = np.array([np.nan if v is None else v for v in s], float) / 1000.0
        n = len(x)
        if n < 2 * (e + r):
            continue
        hits = []
        for side in ("start", "end"):
            edge = slice(0, e) if side == "start" else slice(n - e, n)
            near = slice(e, e + r) if side == "start" else slice(n - e - r, n - e)
            ref = x[near]
            if np.isfinite(ref).sum() < 20:
                continue
            lvl = np.nanmedian(ref)
            mad = np.nanmedian(np.abs(ref - lvl)) + 1e-3
            dev = np.abs(x[edge] - lvl)
            thr = max(abs_mV, k * mad)
            bad = np.isfinite(dev) & (dev > thr)
            # isolated: the interior just inside the edge must be back near the level
            inner = x[near][:10] if side == "start" else x[near][-10:]
            if bad.any() and np.nanmax(np.abs(inner - lvl)) < thr:
                idx = np.arange(n)[edge][bad]
                lo, hi = (0, idx.max() + 1) if side == "start" else (idx.min(), n)
                x[lo:hi] = np.nan
                hits.append({"side": side, "max_dev_mV": round(float(np.nanmax(dev)), 2), "masked_ms": int(2 * (hi - lo))})
        if hits:
            out["leads"][lead]["samples_uV"] = [None if not np.isfinite(v) else round(float(v * 1000), 1) for v in x]
            out["leads"][lead]["coverage"] = round(float(np.isfinite(x).mean()), 4)
            report[lead] = hits
    out.setdefault("postprocessing", []).append({"step": "P6_edge_spikes", "masked": report})
    return out, report
