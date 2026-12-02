"""P1: Einthoven / Goldberger consistency for the six limb leads.

Physics: the six limb leads have only two degrees of freedom. With basis (I, II):
    III = II - I,  aVR = -(I + II)/2,  aVL = I - II/2,  aVF = II - I/2
On a 3x4 + rhythm printout, leads are simultaneous only within a column:
    column 1: I, III (short) + II (rhythm strip)          -> 3 readings, 2 unknowns, 1 constraint
    column 2: aVR, aVL, aVF (short) + II (rhythm strip)   -> 4 readings, 2 unknowns, 2 constraints
At every sample we solve the weighted least-squares (I, II) and re-derive all limb leads present there. This averages
out independent errors and fills short gaps (NaN) in one lead from the others.

Guard: if the rhythm strip is clearly time-shifted against the column's short leads (as on the Mindray scans), a
per-sample projection would smear the waveform. We then do NOT project; we only report the shift (fixed by P2/P3).
Returns a new doc (input not modified) and a report that also feeds the quality checks (Q1).
"""
from __future__ import annotations

import copy

import numpy as np

FS = 500
# rows: lead, columns: coefficients on (I, II)
COEF = {"I": (1.0, 0.0), "II": (0.0, 1.0), "III": (-1.0, 1.0),
        "aVR": (-0.5, -0.5), "aVL": (1.0, -0.5), "aVF": (-0.5, 1.0)}
COLUMNS = (("I", "III"), ("aVR", "aVL", "aVF"))


def _seg(doc, lead):
    L = doc["leads"][lead]
    x = np.array([np.nan if v is None else v for v in L["samples_uV"]], float)
    i0 = int(round(L["start_s"] * FS))
    return x, i0


def _rel_rms(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 50:
        return np.nan
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)) / (np.sqrt(np.mean(b[m] ** 2)) + 1e-9))


def _ii_from_column(vals):
    """Estimate II from the short leads of a column alone (independent of the rhythm strip)."""
    if "I" in vals:                      # column 1: II = I + III
        return vals["I"] + vals["III"]
    return (vals["aVF"] - vals["aVR"]) / 1.5   # column 2: aVF - aVR = 1.5 II  (from the basis above)


def project(doc, max_shift_ms=200, shift_guard_ms=16, min_gain=0.10, project_below=0.20):
    """Modes per column (decided automatically):
      residual < project_below and no time shift -> full projection (all limb samples replaced by the consistent fit)
      otherwise, no time shift                     -> gap filling only (only NaN samples are filled, measured samples kept)
      time shift detected                          -> nothing changed, flagged
    Rationale (tests 2026-10-22): equal-weight projection helps clean pages (+0.1 dB) but spreads one bad lead into the
    others on photos (-1 to -1.6 dB), because with 1-2 constraints the faulty lead cannot be identified."""
    out = copy.deepcopy(doc)
    rII, r0 = _seg(doc, "II")                      # rhythm strip (full width)
    report = {"columns": [], "applied": False}
    new_II = rII.copy()
    for names in COLUMNS:
        vals, i0, n = {}, None, None
        for nm in names:
            x, s = _seg(doc, nm)
            vals[nm], i0, n = x, s, len(x)
        ii_col = _ii_from_column(vals)
        ii_rh = rII[i0 - r0: i0 - r0 + n]
        before = _rel_rms(ii_col, ii_rh)
        # time-shift check between the column's short leads and the rhythm strip
        best = (before, 0)
        for k in range(-max_shift_ms // 2, max_shift_ms // 2 + 1, 2):
            a = i0 - r0 + k
            if a < 0 or a + n > len(rII):
                continue
            r = _rel_rms(ii_col, rII[a: a + n])
            if np.isfinite(r) and r < best[0] - 1e-9:
                best = (r, k)
        shift_ms = 2 * best[1]
        col = {"leads": list(names) + ["II(rhythm)"], "residual_before": before,
               "best_shift_ms": shift_ms, "residual_at_best_shift": best[0]}
        if np.isfinite(before) and abs(shift_ms) > shift_guard_ms and (before - best[0] > min_gain or before > 0.5):
            col["action"] = "skipped: rhythm strip and column are time-shifted (needs P2/P3 alignment)"
            report["columns"].append(col)
            continue
        # per-sample weighted least squares for (I, II), equal weights, using whichever readings exist
        readings = {nm: vals[nm] for nm in names}
        readings["II"] = ii_rh
        A_all = np.array([COEF[nm] for nm in readings])
        Y = np.vstack([readings[nm] for nm in readings])               # (k, n)
        fit = {nm: np.full(n, np.nan) for nm in readings}
        for t in range(n):
            m = np.isfinite(Y[:, t])
            if m.sum() < 2:
                continue
            A = A_all[m]
            if np.linalg.matrix_rank(A) < 2:
                continue
            b, *_ = np.linalg.lstsq(A, Y[m, t], rcond=None)
            for j, nm in enumerate(readings):
                fit[nm][t] = A_all[j] @ b
        full = np.isfinite(before) and before < project_below
        for nm in names:
            keep = vals[nm] if not full else np.full(n, np.nan)
            merged = np.where(np.isfinite(keep), keep, fit[nm])
            out["leads"][nm]["samples_uV"] = [None if not np.isfinite(v) else round(float(v), 1) for v in merged]
        if full:
            new_II[i0 - r0: i0 - r0 + n] = fit["II"]
        else:
            seg = new_II[i0 - r0: i0 - r0 + n]
            new_II[i0 - r0: i0 - r0 + n] = np.where(np.isfinite(seg), seg, fit["II"])
        col["action"] = "projected" if full else "gap-filled only (residual too high to know which lead is wrong)"
        report["applied"] = True
        report["columns"].append(col)
    out["leads"]["II"]["samples_uV"] = [None if not np.isfinite(v) else round(float(v), 1) for v in new_II]
    # coverage may have increased (gap filling)
    for nm in COEF:
        s = out["leads"][nm]["samples_uV"]
        out["leads"][nm]["coverage"] = round(sum(v is not None for v in s) / max(1, len(s)), 4)
    worst = max([c["residual_before"] for c in report["columns"] if np.isfinite(c["residual_before"])], default=np.nan)
    report["limb_inconsistency"] = worst
    out.setdefault("postprocessing", []).append({"step": "P1_limb_consistency", **report})
    return out, report
