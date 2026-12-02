"""Image-only accuracy check: does the digitized trace lie on the ECG ink of the image? (no original signal needed)

Inputs: the geometry file the digitizer writes with --save-geometry (<name>_geometry.npz):
  image      straightened page image (H, W, 3) uint8         lines      traced pixel path per detected row: y for each column
  text_prob  text/label probability map (H, W) uint8         px_per_mm  page scale
  template   layout (3x4 + rhythm strip)

Reference mask = the ECG INK, taken from the image itself (never from the model's trace):
  dark pixels in every colour channel (the pink/red grid is bright in at least one channel, so it drops out),
  minus printed text / lead labels (text map > 0.5, slightly enlarged) and specks smaller than 4 px.
Prediction mask = the digitizer's traced path redrawn as a 1-px line (consecutive columns joined vertically).

Scores, per lead and for the page, with a tolerance band of TOL_MM (0.25 mm, about 2-3 px; a printed line is 2-4 px thick):
  precision    share of redrawn trace pixels that lie on ink            (low = trace drawn where there is no ink: noise,
                                                                         grid or text read as signal, wrong row)
  recall       share of ink pixels covered by the redrawn trace         (low = ink missed: gaps, cut peaks)
  dice         2 * precision * recall / (precision + recall)            (tolerant Dice / boundary-F score)
  peak_recall  recall restricted to tall strokes (QRS columns: ink taller than PEAK_MM) -> the R/S-peak check

What it CANNOT see: wrong gain or paper speed (redrawing uses the same scale), swapped lead labels, timing between leads.
Use the physics checks (Einthoven/Goldberger in the digitizer output) and OCR measurement cross-checks for those.
"""
from __future__ import annotations

import json
import os

import numpy as np

TOL_MM = 0.25
PEAK_MM = 3.0
GRID = {"3x4": [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"], ["II rhythm"]]}


# --------------------------------------------------------------------------------------------- masks
def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m
    from scipy.ndimage import binary_dilation
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return binary_dilation(m, structure=(xx * xx + yy * yy) <= r * r)


def ink_mask(img: np.ndarray, text_prob: np.ndarray | None, px_per_mm: float) -> tuple[np.ndarray, float]:
    """Dark ink, grid removed. Threshold = Otsu on the brightest channel, capped so the pink grid never counts."""
    from scipy.ndimage import label
    g = img.max(axis=2).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    hist = np.bincount(g.astype(np.uint8).ravel(), minlength=256).astype(float)
    w = np.cumsum(hist); mu = np.cumsum(hist * np.arange(256)); tot = w[-1]
    between = (mu[-1] * w / tot - mu) ** 2 / np.maximum(w * (tot - w), 1)
    thr = float(min(np.argmax(between), 150))
    ink = g < thr
    if text_prob is not None:
        ink &= ~_dilate(text_prob > 127, max(1, int(round(0.5 * px_per_mm))))
    lab, n = label(ink)
    if n:
        sizes = np.bincount(lab.ravel())
        ink &= sizes[lab] >= 4
    return ink, thr


def trace_mask(lines: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Redraw each row's path (y per column) as a connected 1-px line."""
    H, W = shape
    m = np.zeros((H, W), bool)
    for row in lines:
        y = row[:W]
        prev = None
        for x in range(len(y)):
            v = y[x]
            if not np.isfinite(v):
                prev = None
                continue
            yi = int(round(v))
            if 0 <= yi < H:
                if prev is None:
                    m[yi, x] = True
                else:
                    a, b = sorted((prev, yi))
                    m[max(0, a):min(H, b + 1), x] = True
            prev = min(max(yi, 0), H - 1)
    return m


# --------------------------------------------------------------------------------------------- lead cells
def lead_cells(lines: np.ndarray, H: int, flipped: bool) -> dict:
    """Cells (y0, y1, x0, x1) for each lead of the 3x4 + rhythm-strip layout, from the traced rows.
    Rows = the 4 longest traced rows ordered top to bottom; the panel x-range is split into 4 equal columns."""
    fin = np.isfinite(lines)
    order = np.argsort(-fin.sum(1))[:4]
    rows = sorted(order, key=lambda i: np.nanmedian(lines[i]))
    if flipped:
        rows = rows[::-1]
    meds = [float(np.nanmedian(lines[i])) for i in rows]
    xs = np.flatnonzero(fin[rows].any(0))
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    bounds = [0] + [int((meds[k] + meds[k + 1]) / 2) for k in range(len(meds) - 1)] + [H]
    cells = {}
    for r, names in enumerate(GRID["3x4"][:len(rows)]):
        y0, y1 = bounds[r], bounds[r + 1]
        if len(names) == 1:
            cells[names[0]] = (y0, y1, x0, x1)
        else:
            w = (x1 - x0) / 4
            for c, nm in enumerate(names):
                cells[nm] = (y0, y1, int(x0 + c * w), int(x0 + (c + 1) * w))
    return cells


# --------------------------------------------------------------------------------------------- scoring
def _scores(ink, pred, ink_tol, pred_tol, peak_cols):
    n_pred, n_ink = int(pred.sum()), int(ink.sum())
    if n_pred == 0 or n_ink == 0:
        return dict(precision=None, recall=None, dice=None, peak_recall=None, ink_px=n_ink, trace_px=n_pred)
    p = float((pred & ink_tol).sum() / n_pred)
    r = float((ink & pred_tol).sum() / n_ink)
    d = 2 * p * r / (p + r) if p + r > 0 else 0.0
    pk = ink & peak_cols[None, :]
    pr = float((pk & pred_tol).sum() / pk.sum()) if pk.sum() >= 20 else None
    return dict(precision=round(p, 3), recall=round(r, 3), dice=round(d, 3),
                peak_recall=None if pr is None else round(pr, 3), ink_px=n_ink, trace_px=n_pred)


GOOD, FAIR = 0.97, 0.90      # provisional, from images with a known original: clean print 0.99 (SNR 15 dB),
                             # colour scan 0.90 (V3/V4 traces missed), phone photo 0.86


def grade(d):
    return None if d is None else "good" if d >= GOOD else "fair" if d >= FAIR else "poor"


def dice_check(geometry_npz: str, out_dir: str, name: str | None = None, tol_mm: float = TOL_MM, verbose=True) -> dict:
    g = np.load(geometry_npz, allow_pickle=False)
    img, lines, tp = g["image"], g["lines"].astype(float), g["text_prob"]
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    ppm = float(g["px_per_mm"]); H, W = img.shape[:2]
    # traced rows are stored from the first column that has signal: put them back at their true x position
    xo = int(g["x_offset"]) if "x_offset" in g.files else 0
    full = np.full((lines.shape[0], W), np.nan)
    n = min(lines.shape[1], W - xo)
    full[:, xo:xo + n] = lines[:, :n]
    lines = full
    flipped = str(g["is_flipped"]) == "True"
    name = name or os.path.basename(geometry_npz).replace("_geometry.npz", "")
    tol = max(1, int(round(tol_mm * ppm)))
    ink, thr = ink_mask(img, tp if tp.shape == (H, W) else None, ppm)
    pred = trace_mask(lines, (H, W))
    cells = lead_cells(lines, H, flipped)
    # score only inside the traced panel (ignores header, margins, calibration pulse left of the traces)
    panel = np.zeros((H, W), bool)
    for (y0, y1, x0, x1) in cells.values():
        panel[y0:y1, x0:x1] = True
    ink &= panel; pred &= panel
    ink_tol, pred_tol = _dilate(ink, tol), _dilate(pred, tol)
    # tall-stroke (QRS) columns: per cell, columns whose ink is taller than PEAK_MM
    per = {}
    for lead, (y0, y1, x0, x1) in cells.items():
        sub = ink[y0:y1, x0:x1]
        ext = np.zeros(W, bool)
        if sub.any():
            rows_idx = np.where(sub.any(0), (sub.shape[0] - 1 - np.argmax(sub[::-1], 0)) - np.argmax(sub, 0), 0)
            ext[x0:x1] = rows_idx > PEAK_MM * ppm
        s = _scores(ink[y0:y1, x0:x1], pred[y0:y1, x0:x1], ink_tol[y0:y1, x0:x1], pred_tol[y0:y1, x0:x1], ext[x0:x1])
        s["grade"] = grade(s["dice"]); per[lead] = s
    # page level
    allpk = np.zeros(W, bool)
    tot = _scores(ink, pred, ink_tol, pred_tol, allpk)
    pk_vals = [(v["peak_recall"], v["ink_px"]) for v in per.values() if v["peak_recall"] is not None]
    tot["peak_recall"] = round(float(np.average([a for a, _ in pk_vals], weights=[b for _, b in pk_vals])), 3) if pk_vals else None
    worst = min(((v["dice"], k) for k, v in per.items() if v["dice"] is not None), default=(None, None))[1]
    summary = dict(dice=tot["dice"], precision=tot["precision"], recall=tot["recall"], peak_recall=tot["peak_recall"],
                   grade=grade(tot["dice"]), worst_lead=worst,
                   poor_leads=[k for k, v in per.items() if v["grade"] == "poor"],
                   fair_leads=[k for k, v in per.items() if v["grade"] == "fair"], tolerance_px=tol, px_per_mm=round(ppm, 2),
                   ink_threshold=thr, template=str(g["template"]),
                   definition=("Tolerant Dice between the ECG ink in the image (dark pixels, grid and text removed) and the "
                               f"digitizer's traced path, within {tol_mm} mm. precision = trace on ink, recall = ink covered, "
                               f"peak_recall = recall in QRS columns (ink taller than {PEAK_MM} mm). Thresholds: >={GOOD} good, "
                               f">={FAIR} fair, else poor (provisional; see README). Checks tracing only: cannot detect "
                               "wrong gain/paper speed, swapped leads or timing errors."))
    res = dict(summary=summary, per_lead=per, inputs=dict(geometry=os.path.abspath(geometry_npz)))
    os.makedirs(out_dir, exist_ok=True)
    p = lambda s: os.path.join(out_dir, f"{name}_{s}")  # noqa: E731
    json.dump(res, open(p("dice.json"), "w"), indent=1)
    _overlay(img, ink, pred, ink_tol, pred_tol, cells, per, summary, p("dice_overlay.png"), name)
    if verbose:
        print(f"\n{name}: Dice {summary['dice']} ({summary['grade']}) | precision {summary['precision']} | recall "
              f"{summary['recall']} | peak recall {summary['peak_recall']} | worst lead {worst}"
              + (f" | POOR leads: {', '.join(summary['poor_leads'])}" if summary["poor_leads"] else ""))
        print(f"{'lead':10} {'dice':>6} {'prec':>6} {'recall':>7} {'peak':>6}")
        f_ = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        for k, v in per.items():
            print(f"{k:10} {f_(v['dice']):>6} {f_(v['precision']):>6} {f_(v['recall']):>7} {f_(v['peak_recall']):>6}")
        print(f"outputs in {os.path.abspath(out_dir)}")
    return res


def _overlay(img, ink, pred, ink_tol, pred_tol, cells, per, summary, path, name):
    """Original image (faded) + redrawn trace in RED; ink the trace missed in BLUE; trace with no ink under it in ORANGE."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import binary_dilation
    base = (255 - (255 - img.astype(np.float32)) * 0.55).astype(np.uint8)
    out = base.copy()
    missed = ink & ~pred_tol
    stray = pred & ~ink_tol
    thick = lambda m: binary_dilation(m, iterations=1)  # noqa: E731
    out[thick(missed)] = (40, 90, 255)
    out[thick(pred & ~stray)] = (220, 0, 0)
    out[thick(stray)] = (255, 150, 0)
    H, W = img.shape[:2]
    fig, ax = plt.subplots(figsize=(min(22, W / 110), min(16, H / 110)))
    ax.imshow(out); ax.axis("off")
    for lead, (y0, y1, x0, x1) in cells.items():
        v = per[lead]
        ax.text(x0 + 6, y0 + 22, f"{lead}  Dice {v['dice'] if v['dice'] is not None else '-'}"
                + (f"  peak {v['peak_recall']}" if v["peak_recall"] is not None else ""),
                fontsize=9, fontweight="bold", color="black", bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=1.5))
    ax.set_title(f"{name}: digitized trace (red) on the image | missed ink (blue) | trace without ink (orange) | "
                 f"Dice {summary['dice']} ({summary['grade']}), peak recall {summary['peak_recall']}", fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", required=True, help="<name>_geometry.npz written by the digitizer (--save-geometry)")
    ap.add_argument("--out", required=True); ap.add_argument("--name"); ap.add_argument("--tol-mm", type=float, default=TOL_MM)
    a = ap.parse_args()
    dice_check(a.geometry, a.out, a.name, a.tol_mm)


if __name__ == "__main__":
    main()
