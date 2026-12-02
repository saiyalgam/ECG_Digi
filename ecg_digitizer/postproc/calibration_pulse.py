"""P5: gain check from the printed calibration pulses (failures F6, F17; and 5/20 mm/mV printouts).

STATUS (2026-10-22, v3): REPORT-ONLY. v3: rescaling is opt-in (allow_rescale=False) after a x4 false rescale on the
first realistic test image; rows must agree within 10 %; 2.5 mm/mV dropped. v2: Precision +/-5-10 % (synthetic 10.2-10.6 mm, Mindray 9.0-9.3 mm for a
true 10 mm), recall low (scans/photos often missed). Safe by design: confirms only when >= 2 rows agree, rescales
only when >= 2 rows agree on another standard gain. To be improved with the U-Net 'text/other' pixel class (needs
the GPU output cache, D4) and tested on 5 mm/mV synthetic pages (needs the generator patch, D1).

The calibration pulse at the start of each row is exactly 1 mV tall (typically 0.2 s wide). Its height in grid
millimetres IS the printed gain (10 mm -> 10 mm/mV, 5 mm -> 5 mm/mV). We measure it on the image, independent of the
digitizer:
  1. trace-ink mask: dark, low-redness pixels (excludes red/pink grids; for black-and-white pages the grid is
     thinner/lighter and is removed by the vertical-run length rule)
  2. long vertical ink runs in the left part of the page; a pulse = two runs of matching top/bottom ~4-7 mm apart
     with ink along the top between them
  3. local grid spacing (px per mm) in the pulse's neighbourhood from the autocorrelation of the grid-line profile
     (local, so photos with perspective are measured correctly)
  4. gain = pulse height (px) / (px per mm)
Decision vs the layout template gain (e.g. 10 mm/mV):
  within +/-12 %          -> confirmed, no change
  matches 5 or 20 mm/mV   -> rescale all leads by template/detected, flag "non-standard gain"
  otherwise / no pulse    -> no change, reported (quality check can flag "gain could not be verified")
"""
from __future__ import annotations

import copy

import numpy as np

STD_GAINS = (5.0, 10.0, 20.0)   # 2.5 mm/mV removed (v3): practically never used on 12-lead paper, and it turned a
                                # mis-measured 2.77 mm into a x4 rescale (realistic test image 00122: -9.9 dB)
MAX_ROW_SPREAD_PCT = 10.0       # rows of one page share one gain; more spread = measurement error, never act on it


def _load(path, width=2400):
    import cv2
    if path.lower().endswith(".pdf"):
        import pymupdf
        doc = pymupdf.open(path)
        page = doc[0]
        imgs = sorted(page.get_images(full=True), key=lambda im: im[2] * im[3], reverse=True)
        if imgs and imgs[0][2] * imgs[0][3] > 1_000_000:          # same choice as the demo: embedded image
            x = doc.extract_image(imgs[0][0])
            im = cv2.imdecode(np.frombuffer(x["image"], np.uint8), cv2.IMREAD_COLOR)
        else:
            z = width / page.rect.width
            pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z))
            im = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3][:, :, ::-1].copy()
    else:
        im = cv2.imread(path, cv2.IMREAD_COLOR)
    f = width / im.shape[1]
    return cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im


def _ink_mask(im):
    b, g, r = [im[:, :, i].astype(np.int16) for i in range(3)]
    gray = (b + g + r) / 3
    notred = (r - g) < 40
    # adaptive: ink is the darkest non-red population (scans/photos are lighter than clean renders)
    thr = min(140, max(70, float(np.percentile(gray[notred], 2)) + 45)) if notred.any() else 115
    return (gray < thr) & notred


def _grid_mask(im):
    b, g, r = [im[:, :, i].astype(np.int16) for i in range(3)]
    gray = (b + g + r) / 3
    reddish = ((r - g) > 25) & (gray > 90)
    return reddish if reddish.mean() > 0.02 else ((gray > 115) & (gray < 215))   # B/W pages: mid-grey lines


def _period(profile, lo=4, hi=20):
    p = profile - profile.mean()
    if np.allclose(p, 0):
        return np.nan
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    ac = ac / (ac[0] + 1e-9)
    seg = ac[lo:hi + 1]
    if seg.size == 0 or seg.max() < 0.1:
        return np.nan
    # smallest strong peak (fundamental), not the global max (which can be the 2 mm / 5 mm harmonic)
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] >= 0.6 * seg.max()]
    k = (peaks[0] if peaks else int(np.argmax(seg))) + lo
    if 1 <= k - 1 and k + 1 < len(ac):                              # parabolic refinement
        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            return k + 0.5 * (y0 - y2) / den
    return float(k)


def global_px_per_mm(grid):
    """page-wide vertical grid period, fundamental (1 mm) only"""
    return _period(grid.astype(float).mean(1), lo=3, hi=30)


def _local_px_per_mm(grid, x0, x1, y0, y1, pad=80, prior=None):
    h, w = grid.shape
    Y0, Y1 = max(0, y0 - pad), min(h, y1 + pad)
    X0, X1 = max(0, x0 - pad), min(w, x1 + pad)
    sub = grid[Y0:Y1, X0:X1].astype(float)
    if sub.size < 400:
        return np.nan
    if prior and np.isfinite(prior):
        lo, hi = max(3, int(0.7 * prior)), int(1.35 * prior) + 1
        return _period(sub.mean(1), lo=lo, hi=hi)
    return _period(sub.mean(1))          # horizontal grid lines -> vertical spacing (what the pulse height needs)


def find_pulses(im, left_frac=0.18):
    ink = _ink_mask(im)
    grid = _grid_mask(im)
    prior = global_px_per_mm(grid)
    h, w = ink.shape
    W = int(left_frac * w)
    runs = []                                                      # (x, top, bottom)
    min_len = max(25, h // 40)
    for x in range(W):
        col = ink[:, x]
        y = 0
        while y < h:
            if col[y]:
                s = y
                while y < h and col[y]:
                    y += 1
                if y - s >= min_len:
                    runs.append((x, s, y))
            else:
                y += 1
    pulses = []
    used = set()
    runs.sort()
    for i, (xa, ta, ba) in enumerate(runs):
        if i in used:
            continue
        H = ba - ta
        for j in range(i + 1, len(runs)):
            xb, tb, bb = runs[j]
            dx = xb - xa
            if dx < 0.35 * H:                                      # 1 mV x 0.2 s pulse: width ~ 0.5 x height
                continue
            if dx > 0.75 * H:
                break
            if abs(tb - ta) <= 0.06 * H and abs(bb - ba) <= 0.12 * H:
                top_ink = ink[max(0, ta - 3):ta + 4, xa:xb + 1].any(0).mean()
                if top_ink > 0.85:
                    ppm = _local_px_per_mm(grid, xa, xb, ta, ba, prior=prior)
                    pulses.append({"x": int(xa), "top": int(ta), "bottom": int(ba), "height_px": int(H),
                                   "width_px": int(dx), "px_per_mm": None if not np.isfinite(ppm) else round(float(ppm), 3)})
                    used.update({i, j})
                    break
    # one pulse per row: keep the tallest candidate per vertical band
    pulses.sort(key=lambda p: p["top"])
    rows = []
    for p in pulses:
        if rows and abs(p["top"] - rows[-1]["top"]) < 0.5 * p["height_px"]:
            if p["height_px"] > rows[-1]["height_px"]:
                rows[-1] = p
        else:
            rows.append(p)
    for p in rows:
        ppm = p["px_per_mm"]
        # v3: physically impossible measurements are dropped (realistic test set: negative / 0.6 mm "gains" came from
        # a bad sub-pixel refinement); the local spacing must also be within -30/+35 % of the page-wide 1 mm spacing
        # cross-check with the pulse WIDTH: 0.2 s = 5 mm at 25 mm/s gives an independent px/mm (realistic 10151:
        # textured page -> grid 31.5 px/mm, width 7.8 px/mm, true ~7.9). Disagreement > 25 % -> not used.
        ppm_w = p["width_px"] / 5.0
        p["px_per_mm_from_width"] = round(ppm_w, 3)
        if ppm and ppm > 0 and abs(ppm - ppm_w) > 0.25 * ppm_w:
            p["rejected"] = "grid spacing disagrees with pulse width"
            continue
        if ppm and ppm > 0 and (not np.isfinite(prior) or 0.7 * prior <= ppm <= 1.35 * prior):
            h_mm = p["height_px"] / ppm
            if 2.0 <= h_mm <= 25.0:
                p["height_mm"] = round(h_mm, 2)
    return rows


def check_gain(doc, image_path, tol=0.12, allow_rescale=False):
    tpl_gain = float(doc["layout"].get("gain_mm_mV", 10))
    rep = {"template_gain_mm_mV": tpl_gain}
    try:
        im = _load(image_path)
        pulses = find_pulses(im)
    except Exception as e:  # noqa: BLE001
        rep.update(status="not_checked", reason=f"{type(e).__name__}: {e}"[:120])
        return copy.deepcopy(doc), rep
    hs = [p["height_mm"] for p in pulses if p.get("height_mm")]
    rep["pulses"] = pulses
    if not hs:
        rep.update(status="no_pulse_found", action="unchanged (gain not verified)")
        out = copy.deepcopy(doc)
        out.setdefault("postprocessing", []).append({"step": "P5_calibration_pulse", **rep})
        return out, rep
    g = float(np.median(hs))
    rep["detected_gain_mm_mV"] = round(g, 2)
    rep["row_spread_pct"] = round(100 * (max(hs) - min(hs)) / g, 1) if len(hs) > 1 else 0.0
    out = copy.deepcopy(doc)
    if len(hs) < 2:
        # v2 rule: a single candidate is never conclusive (demo test: a non-pulse on Tricog 'confirmed' 10.3 mm,
        # and wrong grid spacing gave 1.8-4.7 mm on others)
        rep.update(status="not_conclusive_single_candidate", action="unchanged (gain not verified)")
    elif abs(g - tpl_gain) <= tol * tpl_gain:
        rep.update(status="confirmed", action="unchanged")
    else:
        near = min(STD_GAINS, key=lambda s: abs(s - g))
        agree = [h for h in hs if abs(h - near) <= tol * near]
        consistent = rep["row_spread_pct"] <= MAX_ROW_SPREAD_PCT
        if allow_rescale and consistent and abs(g - near) <= tol * near and near != tpl_gain and len(agree) >= 2:
            f = tpl_gain / near
            for L in out["leads"].values():
                L["samples_uV"] = [None if v is None else round(v * f, 1) for v in L["samples_uV"]]
            out["layout"]["gain_mm_mV"] = near
            rep.update(status="non_standard_gain", action=f"rescaled all leads x{f:g} (printed gain {near:g} mm/mV)")
        else:
            if not consistent:
                rep.update(status="not_conclusive_rows_disagree",
                           action=f"unchanged (row-to-row spread {rep['row_spread_pct']} % > {MAX_ROW_SPREAD_PCT} %: measurement unreliable)")
                out.setdefault("postprocessing", []).append({"step": "P5_calibration_pulse", **rep})
                return out, rep
            if len(hs) < 3:
                rep.update(status="not_conclusive_two_rows",
                           action="unchanged (an unexpected gain needs >= 3 agreeing rows before it is flagged)")
                out.setdefault("postprocessing", []).append({"step": "P5_calibration_pulse", **rep})
                return out, rep
            rep.update(status="unexpected_gain" if len(hs) >= 2 else "unverified_single_pulse",
                       action="unchanged; " + ("possible scale error, flag for review" if len(hs) >= 2
                                               else "one candidate pulse only, never enough to rescale"))
    out.setdefault("postprocessing", []).append({"step": "P5_calibration_pulse", **rep})
    return out, rep
