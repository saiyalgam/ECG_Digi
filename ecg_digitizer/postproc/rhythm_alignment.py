"""P2: rhythm-strip-anchored inter-lead time alignment.

On a 3x4 + rhythm printout, every column's short leads were recorded at the same seconds as the rhythm strip segment
directly below them, and a QRS complex happens at the same moment in all leads. Photos/scans break this (perspective,
curl): each short lead ends up shifted and slightly stretched relative to the rhythm strip (12-46 ms in our data).

Method per short lead:
  1. QRS-energy envelope (5-30 Hz band-pass, |.|, 40 ms smoothing) for the lead and for the rhythm-strip segment.
     We align QRS *energy* (onset-to-offset as a whole), not individual R peaks: R-peak timing genuinely differs
     between leads (e.g. V1 S wave vs II R wave) and must be preserved.
  2. Offset = argmax of the normalised cross-correlation (+/- max_shift).
     Stretch: offsets estimated on overlapping sub-windows; if they differ consistently, fit a linear time map.
  3. Apply only if the envelope correlation is good (min_corr); otherwise leave the lead untouched and report it.
The rhythm strip is the time reference (it spans the page). A common shift of all leads is clinically harmless.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.signal import butter, filtfilt

FS = 500
SHORT_LEADS = ["I", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _arr(doc, lead):
    L = doc["leads"][lead]
    return np.array([np.nan if v is None else v for v in L["samples_uV"]], float), int(round(L["start_s"] * FS))


def _envelope(x):
    y = np.nan_to_num(x - np.nanmedian(x)) if np.isfinite(x).any() else np.zeros_like(x)
    if len(y) < 60:
        return y
    b, a = butter(2, [5 / (FS / 2), 30 / (FS / 2)], "band")
    e = np.abs(filtfilt(b, a, y))
    k = int(0.04 * FS)
    e = np.convolve(e, np.ones(k) / k, mode="same")
    s = e.std()
    return (e - e.mean()) / s if s > 0 else e * 0


def _best_shift(env_lead, env_ref_full, i0, n, max_shift):
    """shift k (samples) maximising corr(env_lead, env_ref_full[i0+k : i0+k+n])"""
    best, bk = -2.0, 0
    for k in range(-max_shift, max_shift + 1):
        a = i0 + k
        if a < 0 or a + n > len(env_ref_full):
            continue
        r = env_ref_full[a: a + n]
        c = float(np.dot(env_lead, r) / (np.linalg.norm(env_lead) * np.linalg.norm(r) + 1e-9))
        if c > best:
            best, bk = c, k
    return bk, best


def align(doc, max_shift_ms=80, min_corr=0.5, stretch_min_ms=8, n_sub=3):
    out = copy.deepcopy(doc)
    rII, r0 = _arr(doc, "II")
    env_r = _envelope(rII)
    ms = int(max_shift_ms * FS / 1000)
    report = {"leads": {}, "applied": []}
    for lead in SHORT_LEADS:
        x, i0 = _arr(doc, lead)
        n = len(x)
        if np.isfinite(x).sum() < 0.5 * n:
            report["leads"][lead] = {"action": "skipped: too little signal"}
            continue
        env_l = _envelope(x)
        k, c = _best_shift(env_l, env_r, i0 - r0, n, ms)
        info = {"shift_ms": 2 * k, "corr": round(c, 3)}
        if c < min_corr:
            info["action"] = "unchanged: weak QRS correlation with the rhythm strip"
            report["leads"][lead] = info
            continue
        # local stretch: offsets on sub-windows (centre times) -> linear time map t_true = t + (p0 + p1 * t)
        w = n // n_sub
        cs, ks = [], []
        for j in range(n_sub):
            s0 = max(0, j * w - w // 2) if n_sub > 1 else 0
            s1 = min(n, s0 + w + w // 2)
            kj, cj = _best_shift(env_l[s0:s1], env_r, i0 - r0 + s0, s1 - s0, ms)
            if cj >= min_corr:
                cs.append((s0 + s1) / 2)
                ks.append(kj)
        t = np.arange(n, dtype=float)
        if len(ks) >= 2 and (max(ks) - min(ks)) * 2 >= stretch_min_ms:
            p1, p0 = np.polyfit(cs, ks, 1)
            shift = p0 + p1 * t
            info["stretch_ms_over_lead"] = round(float(2 * (shift[-1] - shift[0])), 1)
        else:
            shift = np.full(n, float(k))
        # resample: aligned[t] = x(t - shift(t))  (lead content at t+shift belongs at t)
        src = t - shift
        fin = np.isfinite(x)
        y = np.interp(src, t[fin], x[fin], left=np.nan, right=np.nan) if fin.sum() > 1 else x
        # do not invent data across original gaps
        gap = np.interp(src, t, (~fin).astype(float), left=1, right=1) > 0.5
        y[gap] = np.nan
        out["leads"][lead]["samples_uV"] = [None if not np.isfinite(v) else round(float(v), 1) for v in y]
        out["leads"][lead]["coverage"] = round(float(np.isfinite(y).mean()), 4)
        info["action"] = "aligned"
        report["leads"][lead] = info
        report["applied"].append(lead)
    out.setdefault("postprocessing", []).append({"step": "P2_rhythm_alignment", **report})
    return out, report


# ---------------------------------------------------------------------------------------------------------------
# v2 (2026-10-22): SAFE "gross misregistration" mode = the default to use.
# Tests on the demo set showed the envelope estimator is only ~+/-10 ms precise: applying it to well-aligned pages
# (Tricog, synthetic) cost 5-6 dB of timing-sensitive SNR. It IS reliable for large shifts (Mindray: limb-lead
# physics residual 1.5 -> 0.5 after shifting). So: only large, column-consistent, physics-verified shifts are applied.
COLUMNS_OF = {"I": 0, "III": 0, "aVR": 1, "aVL": 1, "aVF": 1, "V1": 2, "V2": 2, "V3": 2, "V4": 3, "V5": 3, "V6": 3}


def align_safe(doc, min_shift_ms=20, col_tol_ms=20, max_spread_precordial_ms=30, min_physics_gain=0.20):
    """Apply only large shifts. Limb columns (0, 1): candidate shifts are accepted only if the Einthoven/Goldberger
    residual drops by >= min_physics_gain (all candidates first, else the column-consistent subset).
    Precordial columns (2, 3) have no physics check: all leads of the column must agree (spread <= 30 ms) and the
    column median must be >= min_shift_ms."""
    import limb_consistency as P1
    full, rep = align(doc)
    out = copy.deepcopy(doc)
    report = {"mode": "safe (gross misregistration only)", "leads": {}, "applied": [], "columns": {}}
    cand = {l: i["shift_ms"] for l, i in rep["leads"].items() if i.get("action") == "aligned"}

    def try_set(base, leads):
        t = copy.deepcopy(base)
        for l in leads:
            t["leads"][l] = full["leads"][l]
        return t

    for col in range(4):
        leads = [l for l, c in COLUMNS_OF.items() if c == col and l in cand]
        if not leads:
            continue
        shifts = [cand[l] for l in leads]
        med = float(np.median(shifts))
        cinfo = {"candidate_shifts_ms": {l: cand[l] for l in leads}, "column_median_ms": med}
        if abs(med) < min_shift_ms:
            cinfo["action"] = "unchanged (no large shift)"
            report["columns"][col] = cinfo
            continue
        big = [l for l in leads if abs(cand[l]) >= min_shift_ms / 2]
        if col in (0, 1):
            _, rb = P1.project(out)
            b = rb["columns"][col]["residual_before"]
            accepted = None
            for subset in (big, [l for l in big if abs(cand[l] - med) <= col_tol_ms]):
                if not subset:
                    continue
                trial = try_set(out, subset)
                _, ra = P1.project(trial)
                a = ra["columns"][col]["residual_before"]
                if np.isfinite(a) and np.isfinite(b) and a <= (1 - min_physics_gain) * b:
                    accepted, cinfo["physics_residual"] = subset, [round(b, 3), round(a, 3)]
                    out = trial
                    break
            if accepted is None:
                cinfo["action"] = "rejected: physics check did not confirm the shift"
                report["columns"][col] = cinfo
                continue
        else:
            if max(shifts) - min(shifts) > max_spread_precordial_ms:
                cinfo["action"] = "rejected: leads of this column disagree (no physics check available)"
                report["columns"][col] = cinfo
                continue
            accepted = leads
            out = try_set(out, accepted)
        cinfo["action"] = f"shifted {accepted}"
        report["columns"][col] = cinfo
        report["applied"] += accepted
    out.setdefault("postprocessing", []).append({"step": "P2_rhythm_alignment_safe", **report})
    return out, report
