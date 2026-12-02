"""Q1 + Q2: reference-free signal-quality checks, per-lead / overall grade, and disclaimer.

Q1 (checks, no ground truth needed):
  per lead : coverage, gaps (count, longest), non-physiological jumps, flat-line, implausible amplitude,
             high-frequency noise fraction, beat timing vs the rhythm strip
  global   : limb-lead inconsistency + rhythm/column time shift (from P1), baseline ramp on the rhythm strip
             (scanner/photo skew -> false ST deviation), heart-rate plausibility
  image    : Q3 image-level checks + image type (image_quality.py), passed in as image_report; Q4 marks the
             leads under a local defect (stain, spot, glare, fold) and names them in the disclaimer
Q2 (decision): GOOD / CAUTION / REVIEW / REJECT per lead and overall, with reasons, affected leads, re-capture advice,
             and a two-level disclaimer.

THRESHOLDS ARE PROVISIONAL (set from the 10 demo ECGs + the failure analysis, 2026-10-22). They must be calibrated
on the 1,100-image test set with known accuracy (task Q7) before any clinical claim.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ORDER = {"GOOD": 0, "CAUTION": 1, "REVIEW": 2, "REJECT": 3}

T = {  # provisional thresholds
    "cov_reject": 0.80, "cov_caution": 0.95,
    "gap_long_ms_review": 200, "gaps_caution": 2,
    "jumps_review": 3, "jump_mV": 0.6,
    "flat_uV": 20, "max_abs_mV": 5.0,
    "hf_noise_review": 0.35,
    "beat_dt_ms_caution": 30, "beat_dt_ms_review": 60,
    "limb_caution": 0.25, "limb_review": 0.50, "limb_reject": 1.00,
    "shift_ms_review": 20,
    "ramp_mV_caution": 0.15, "ramp_mV_review": 0.25,
    "hr_min": 30, "hr_max": 220,
}

ALWAYS = ("This ECG was digitized automatically from an image. It is intended to support, not replace, clinical "
          "judgement; verify findings against the original ECG.")
POOR = ("Image or reconstruction quality is insufficient for reliable automated interpretation{why}. {leads}This "
        "output must be reviewed by a qualified healthcare professional against the original ECG before any "
        "clinical use.")
REJECT_TXT = ("The ECG could not be reconstructed reliably{why}. Do not use this output for interpretation; "
              "obtain a better image or the original digital ECG.")


def _arr(doc, lead):
    L = doc["leads"][lead]
    return np.array([np.nan if v is None else v for v in L["samples_uV"]], float) / 1000.0, L["start_s"]


def _runs(mask):
    """lengths of True runs"""
    r, n = [], 0
    for v in mask:
        if v:
            n += 1
        elif n:
            r.append(n); n = 0
    if n:
        r.append(n)
    return r


def _rpeaks(x):
    y = np.nan_to_num(x - np.nanmedian(x))
    if len(y) < 100 or np.abs(y).max() < 0.1:
        return np.array([], int)
    b, a = butter(2, [5 / (FS / 2), 30 / (FS / 2)], "band")
    e = np.abs(filtfilt(b, a, y))
    pk, _ = find_peaks(e, height=0.4 * e.max(), distance=int(0.3 * FS))
    return pk


def lead_checks(x, t0, rhythm_peaks_s):
    c = {}
    fin = np.isfinite(x)
    c["coverage"] = round(float(fin.mean()), 3)
    gaps = _runs(~fin)
    c["n_gaps"] = len(gaps)
    c["longest_gap_ms"] = int(2 * max(gaps)) if gaps else 0
    c["n_jumps"] = int(np.sum(np.abs(np.diff(x)) > T["jump_mV"]))
    c["flatline"] = bool(fin.sum() > 100 and np.nanstd(x) * 1000 < T["flat_uV"])
    c["max_abs_mV"] = round(float(np.nanmax(np.abs(x))), 2) if fin.any() else None
    if fin.sum() > 200:
        y = np.nan_to_num(x - np.nanmean(x))
        b, a = butter(2, 40 / (FS / 2), "high")
        c["hf_noise_fraction"] = round(float(np.var(filtfilt(b, a, y)) / (np.var(y) + 1e-12)), 3)
    pk = _rpeaks(x)
    if len(pk) and len(rhythm_peaks_s):
        dts = [1000 * min(abs((t0 + p / FS) - r) for r in rhythm_peaks_s) for p in pk]
        c["beat_dt_vs_rhythm_ms"] = round(float(np.median(dts)), 1)
    # beats the rhythm strip shows inside this lead's window but this lead lacks (missing tall QRS, crossover loss)
    t1 = t0 + len(x) / FS
    exp = [r for r in rhythm_peaks_s if t0 + 0.1 < r < t1 - 0.1]
    ptp = float(np.nanmax(x) - np.nanmin(x)) if fin.any() else 0.0
    if len(exp) >= 2 and ptp >= 0.5:   # only leads with clearly visible QRS (small-QRS leads give false alarms)
        found = sum(any(abs((t0 + p / FS) - r) < 0.12 for p in pk) for r in exp)
        c["beats_expected"] = len(exp)
        c["beats_missing"] = int(len(exp) - found)
    return c


def grade_lead(name, c):
    g, why = "GOOD", []
    def up(level, reason):
        nonlocal g
        if ORDER[level] > ORDER[g]:
            g = level
        why.append(reason)
    if c["coverage"] < T["cov_reject"]:
        up("REJECT", f"only {c['coverage']:.0%} of the trace could be read")
    elif c["coverage"] < T["cov_caution"]:
        up("CAUTION", f"{c['coverage']:.0%} of the trace read")
    if c["flatline"]:
        up("REJECT", "flat line (no signal detected)")
    if c["longest_gap_ms"] > T["gap_long_ms_review"]:
        up("REVIEW", f"gap of {c['longest_gap_ms']} ms")
    elif c["n_gaps"] >= T["gaps_caution"]:
        up("CAUTION", f"{c['n_gaps']} short gaps")
    if c["n_jumps"] >= T["jumps_review"]:
        up("REVIEW", f"{c['n_jumps']} abrupt jumps (possible trace crossing or split peaks)")
    elif c["n_jumps"] > 0:
        up("CAUTION", f"{c['n_jumps']} abrupt jump(s)")
    if c["max_abs_mV"] is not None and c["max_abs_mV"] > T["max_abs_mV"]:
        up("REVIEW", f"implausible amplitude {c['max_abs_mV']} mV")
    if c.get("hf_noise_fraction", 0) > T["hf_noise_review"]:
        up("REVIEW", "high-frequency noise")
    if c.get("beats_missing", 0) > 0 and name != "II":
        up("REVIEW" if c["beats_missing"] >= 2 else "CAUTION",
           f"{c['beats_missing']} of {c['beats_expected']} beats seen on the rhythm strip are missing in this lead")
    dt = c.get("beat_dt_vs_rhythm_ms")
    if dt is not None and name != "II":
        if dt > T["beat_dt_ms_review"]:
            up("REVIEW", f"beats misaligned with the rhythm strip by ~{dt:.0f} ms")
        elif dt > T["beat_dt_ms_caution"]:
            up("CAUTION", f"beats offset from the rhythm strip by ~{dt:.0f} ms")
    return g, why


def assess(doc, p1_report=None, image_report=None):
    rII, r0 = _arr(doc, "II")
    rpk = _rpeaks(rII)
    rpk_s = [r0 + p / FS for p in rpk]
    per, grades = {}, {}
    for nm in LEADS:
        x, t0 = _arr(doc, nm)
        c = lead_checks(x, t0, rpk_s)
        g, why = grade_lead(nm, c)
        per[nm] = {"grade": g, "reasons": why, "checks": c}
        grades[nm] = g

    glob, overall, reasons, advice = {}, "GOOD", [], set()
    def up(level, reason, adv=None):
        nonlocal overall
        if ORDER[level] > ORDER[overall]:
            overall = level
        reasons.append(reason)
        if adv:
            advice.add(adv)

    # heart rate from the rhythm strip
    if len(rpk) >= 3:
        hr = 60.0 / np.median(np.diff(rpk) / FS)
        glob["heart_rate_bpm"] = round(float(hr), 1)
        if not (T["hr_min"] <= hr <= T["hr_max"]):
            up("REVIEW", f"implausible heart rate {hr:.0f} bpm")
    else:
        up("REVIEW", "too few beats detected on the rhythm strip")
    # baseline ramp on the rhythm strip (skew -> false ST deviation)
    if np.isfinite(rII).sum() > 1000:
        from scipy.ndimage import median_filter
        xb = median_filter(np.nan_to_num(rII, nan=float(np.nanmedian(rII))), size=301)
        ramp = float(np.polyfit(np.arange(len(xb)) / FS, xb, 1)[0] * len(xb) / FS)
        glob["baseline_ramp_mV"] = round(ramp, 2)
        # P7 finding (2026-10-22): the drift is physically consistent across leads (Einthoven holds WITH it) and
        # partly printed on the paper; it barely affects beat-level measurements and is removed by the standard
        # 0.5 Hz high-pass before AI analysis -> informational only, never escalates beyond CAUTION.
        if abs(ramp) > T["ramp_mV_review"]:
            up("CAUTION", f"slow baseline drift {ramp:+.2f} mV across the strip (minor effect on beat-level "
                          "measurements; removed by standard 0.5 Hz filtering before AI analysis)")
    # limb-lead physics (from P1)
    if p1_report:
        inc = p1_report.get("limb_inconsistency")
        shifts = [c["best_shift_ms"] for c in p1_report["columns"]]
        glob["limb_inconsistency"] = None if inc is None or not np.isfinite(inc) else round(float(inc), 2)
        glob["rhythm_vs_column_shift_ms"] = shifts
        if inc is not None and np.isfinite(inc):
            if inc > T["limb_reject"]:
                up("REJECT", f"limb leads are physically inconsistent (Einthoven/Goldberger residual {inc:.2f})")
            elif inc > T["limb_review"]:
                up("REVIEW", f"limb leads partly inconsistent (residual {inc:.2f})")
            elif inc > T["limb_caution"]:
                up("CAUTION", f"limb-lead consistency moderate (residual {inc:.2f})")
        if any(abs(s) > T["shift_ms_review"] for s in shifts):
            up("REVIEW", f"rhythm strip and lead columns are misaligned in time ({max(shifts, key=abs):+d} ms); "
                         "layout of this ECG machine may not be recognised")
    # calibration-pulse gain check (P5, report-only unless >= 2 rows agree)
    p5 = next((st for st in doc.get("postprocessing", []) if st.get("step") == "P5_calibration_pulse"), None)
    if p5:
        glob["gain_check"] = {k: p5.get(k) for k in ("status", "detected_gain_mm_mV", "template_gain_mm_mV", "action")}
        if p5.get("status") == "non_standard_gain":
            up("CAUTION", f"printed gain {p5.get('detected_gain_mm_mV')} mm/mV detected from the calibration pulses; "
                          "amplitudes were rescaled accordingly")
        elif p5.get("status") == "unexpected_gain":
            up("REVIEW", f"calibration pulses indicate {p5.get('detected_gain_mm_mV')} mm/mV, not the expected "
                         f"{p5.get('template_gain_mm_mV')}: amplitudes may be wrong")
    # image-level checks (Q3, image_quality.py): blur, glare, shadows, stains, spots, folds, perspective, image type
    if image_report:
        glob["image_type"] = image_report.get("image_type")
        glob["image_grade"] = image_report.get("grade")
        for fd in image_report.get("findings", []):
            up(fd["level"], f"image: {fd['reason']}")
            for nm in fd.get("leads", []):                     # Q4: a local defect marks the leads it covers
                if nm in per:
                    if ORDER[fd["level"]] > ORDER[per[nm]["grade"]]:
                        per[nm]["grade"] = grades[nm] = fd["level"]
                    per[nm]["reasons"].append(f"image defect over this lead: {fd['reason'].split(',')[0]}")
        fl = {nm for fd in image_report.get("findings", []) for nm in fd.get("leads", [])}   # reported findings only
        glob["image_defect_leads"] = [nm for nm in LEADS if nm in fl]
        advice.update(image_report.get("recapture_advice", []))
    # per-lead roll-up
    bad = [nm for nm in LEADS if grades[nm] in ("REVIEW", "REJECT")]
    rej = [nm for nm in LEADS if grades[nm] == "REJECT"]
    if len(rej) >= 3:
        up("REJECT", f"{len(rej)} leads could not be reconstructed")
    elif rej:
        up("REVIEW", f"lead(s) {', '.join(rej)} could not be reconstructed")
    if len(bad) >= 2:
        up("REVIEW", f"{len(bad)} leads have quality problems")
    elif bad:
        up("CAUTION", f"lead {bad[0]} has quality problems")
    if any(per[nm]["checks"]["coverage"] < T["cov_caution"] for nm in LEADS):
        advice.add("Make sure the whole ECG is in focus, evenly lit and free of glare or shadows.")

    # disclaimer names the 3 most severe reasons (image-type prior last: it applies to every scan/photo)
    shown = sorted(reasons, key=lambda r: ("reconstructions from this kind" in r))[:3]
    why = (" (" + "; ".join(shown) + ")") if reasons else ""
    leads_txt = (f"Lead(s) {', '.join(bad)} may be inaccurate. " if bad else "")
    img_leads = [nm for nm in glob.get("image_defect_leads", []) if nm not in bad]
    if img_leads:
        leads_txt += f"Image defects lie over lead(s) {', '.join(img_leads)}; check these against the original. "
    disclaimer = [ALWAYS]
    if overall == "REVIEW":
        disclaimer.append(POOR.format(why=why, leads=leads_txt))
    elif overall == "REJECT":
        disclaimer.append(REJECT_TXT.format(why=why))
    elif overall == "CAUTION":
        disclaimer.append("Some quality issues were detected" + why + ". " + leads_txt + "Interpret with caution.")
    return {
        "overall_grade": overall,
        "reasons": reasons,
        "per_lead": per,
        "global_checks": glob,
        "disclaimer": " ".join(disclaimer),
        "recapture_advice": sorted(advice),
        "requires_professional_review": overall in ("REVIEW", "REJECT"),
        "thresholds_status": "provisional (not yet calibrated on the test set, task Q7)",
    }
