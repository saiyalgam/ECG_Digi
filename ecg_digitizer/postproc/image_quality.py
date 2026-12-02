"""Q3: image-level quality checks (reference-free, CPU, ~1-3 s per page) + image-type heuristic.

Signal-level checks (quality.py) only see what the digitizer produced. Some image problems corrupt the trace in ways
the signal still looks plausible (a fold that bends a lead, a stain over a QRS, a blurred photo that widens the QRS,
small timing errors on low-resolution runs). This module looks
at the image itself.

Features (same definitions as laptop_job3/quality_features.py, so the Q7 calibration on the 1,100-image test set
applies directly; computed on a copy resized to 1600 px on the long side):
  sharpness, tenengrad   blur
  glare_frac/glare_blob  highlights brighter than the surrounding paper (specular glare)
  illum_uneven           shadows / vignetting
  contrast, sat_mean     faded print; colour vs black-and-white
  grid_period_px, grid_strength, moire_score   grid resolution; photo of a screen
  skew_deg, line_angle_std                     tilt; perspective / curl
  crease_score           long straight non-grid lines (folds, creases)
  stain_frac             background colour far from the paper colour (stains, soaking, mould)
  dark_blob_frac         thick dark blobs that are not thin lines (spots, ink, fingers)

Image type (heuristic until the Q5 classifier is trained on the laptop features):
  digital_export   PDF with the machine's waveform image embedded (e.g. ReMeDi/Tricog 2880x1560) or a vector PDF
  scan             flat, evenly lit, no perspective (flatbed scan or scanned PDF)
  photo            camera image (EXIF, or camera-shaped size), perspective / uneven light
  screen_photo     camera image of a monitor (large dark surround)

Accuracy prior by type (fine-tuned model, EIDB D0 fold 10, failed runs excluded; eval/overnight/e3_ci_by_type.py):
digital renders 16.3 dB (85/100), scans 7.4 dB (57/100), photos of paper 6.5 dB (53/100; phone photo of a clean
print 42/100), photo of a monitor 7.1 dB (56/100) -> any real scan/photo is REVIEW by default: the waveform is usable
as a guide but must be checked against the paper by a qualified professional. (Q7: every image < 5 dB is REVIEW.)

THRESHOLDS ARE PROVISIONAL (10 demo images, 2026-10-22); calibrate with task Q7.
"""
from __future__ import annotations

import time

import numpy as np

LONG = 1600
ORDER = {"GOOD": 0, "CAUTION": 1, "REVIEW": 2, "REJECT": 3}

T = {  # provisional thresholds (on the 1600 px copy)
    "sharp_review": 60.0, "sharp_caution": 150.0,
    "glare_blob_caution": 0.002, "glare_blob_review": 0.01,
    "illum_caution": 0.20, "illum_review": 0.40,
    "contrast_review": 60.0,
    "stain_caution": 0.05, "stain_review": 0.15,
    "dark_blob_caution": 0.003, "dark_blob_review": 0.01,
    "crease_caution": 1.0, "crease_review": 3.0,
    "skew_caution": 2.0, "angle_std_caution": 0.8, "angle_std_review": 2.0,
    "moire_screen": 3.0,
}


def load_image(path):
    """BGR uint8 array, long side <= LONG. PDFs: embedded waveform image (as the digitizer uses) or a page render."""
    import cv2
    info = {}
    if path.lower().endswith(".pdf"):
        import io
        import fitz
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        doc = fitz.open(path)
        page = doc[0]
        imgs = sorted(page.get_images(full=True), key=lambda im: im[2] * im[3], reverse=True)
        if imgs and imgs[0][2] * imgs[0][3] > 1_000_000:
            x = doc.extract_image(imgs[0][0])
            pim = Image.open(io.BytesIO(x["image"]))
            info.update(pdf_mode="embedded_image", width=pim.size[0], height=pim.size[1])
            pim.draft("RGB", (LONG, LONG))                  # fast reduced-size JPEG decode (1200 dpi scans)
            im = cv2.cvtColor(np.array(pim.convert("RGB")), cv2.COLOR_RGB2BGR)
            info["pdf_has_text_layer"] = bool(page.get_text().strip())
        else:
            z = LONG / max(page.rect.width, page.rect.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(z, z))
            im = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3][:, :, ::-1].copy()
            info.update(pdf_mode="vector_render", width=pix.width, height=pix.height)
    else:
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("unreadable image")
        info.update(pdf_mode=None, width=im.shape[1], height=im.shape[0])
        try:                                               # camera make/model, when the EXIF was not stripped
            from PIL import Image
            e = Image.open(path).getexif()
            cam = " ".join(str(e.get(t, "")).strip() for t in (271, 272)).strip()
            if cam:
                info["exif_camera"] = cam
        except Exception:  # noqa: BLE001
            pass
    f = LONG / max(im.shape[:2])
    if f < 1:
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return im, info


def features_from_array(im, regions=None):
    """Same maths as laptop_job3/quality_features.features(), except the line features (skew, angle spread, crease)
    are computed at 800 px here (speed). Q7 calibration uses these server features (eval/overnight/j2)."""
    import cv2
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, w = g.shape
    f = {}
    f["sharpness"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx, gy = cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1)
    f["tenengrad"] = float(np.mean(gx ** 2 + gy ** 2))
    k = max(31, (min(h, w) // 20) | 1)
    bg = cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), k)
    paper_local = cv2.medianBlur(g, 2 * k + 1)
    sat = ((g.astype(np.int16) - paper_local.astype(np.int16)) > 25) & (hsv[:, :, 1] < 40) & (g > 200)
    sat = cv2.morphologyEx(sat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    f["glare_frac"] = float(sat.mean())
    n, _, stats, _ = cv2.connectedComponentsWithStats(sat.astype(np.uint8), 8)
    f["glare_blob"] = float(stats[1:, cv2.CC_STAT_AREA].max() / sat.size) if n > 1 else 0.0
    if regions is not None:
        regions["glare"] = sat
    p5, p50, p95 = np.percentile(bg, [5, 50, 95])
    f["illum_uneven"] = float((p95 - p5) / max(p50, 1))
    p1, p99 = np.percentile(g, [1, 99])
    f["contrast"] = float(p99 - p1)
    f["sat_mean"] = float(hsv[:, :, 1].mean())
    prof = (255 - g).astype(np.float64).mean(0)
    prof -= prof.mean()
    spec = np.abs(np.fft.rfft(prof * np.hanning(len(prof))))
    freqs = np.fft.rfftfreq(len(prof))
    band = (freqs > 1 / 40) & (freqs < 1 / 3)
    if band.any() and spec[band].max() > 0:
        i = np.argmax(np.where(band, spec, 0))
        f["grid_period_px"] = float(1 / freqs[i])
        f["grid_strength"] = float(spec[i] / (np.median(spec[band]) + 1e-9))
        hi = (freqs > 1 / 3) & (freqs < 0.45)
        f["moire_score"] = float(spec[hi].max() / (np.median(spec[band]) + 1e-9)) if hi.any() else 0.0
    else:
        f["grid_period_px"], f["grid_strength"], f["moire_score"] = float("nan"), 0.0, 0.0
    # line features on an 800 px copy: Hough at 0.1 deg was 85-95 % of the run time at 1600 px (4-16 s on t3);
    # at 800 px skew and crease agree on the 10 demo images and it is 3-6x faster. (laptop_job3 used 1600 px.)
    g2 = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    w = g2.shape[1]
    edges = cv2.Canny(g2, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=75, minLineLength=int(0.25 * w), maxLineGap=8)
    ang, crease = [], 0.0
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):   # (N,1,4) or (N,4) depending on OpenCV version
            a = np.degrees(np.arctan2(-(y2 - y1), x2 - x1))
            a = (a + 90) % 180 - 90
            L = float(np.hypot(x2 - x1, y2 - y1))
            if abs(a) < 8:
                ang.append(a)
            elif 12 < abs(a) < 78:
                crease += L
                if regions is not None:
                    regions.setdefault("crease_lines", []).append([2 * x1, 2 * y1, 2 * x2, 2 * y2])  # 1600 px coords
    f["skew_deg"] = float(np.median(ang)) if len(ang) >= 5 else float("nan")
    f["line_angle_std"] = float(np.std(ang)) if len(ang) >= 5 else float("nan")
    f["crease_score"] = float(crease / w)
    blur = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB), 21).astype(np.float32)
    paper = np.median(blur.reshape(-1, 3), axis=0)
    dE = np.sqrt(((blur - paper) ** 2).sum(2))
    f["stain_frac"] = float((dE > 18).mean())
    if regions is not None:
        regions["stain"] = dE > 18
    dark = (g < 90).astype(np.uint8)
    thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    f["dark_blob_frac"] = float(thick.mean())
    if regions is not None:
        regions["dark_blob"] = thick.astype(bool)
    return {k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else (None if isinstance(v, float) else v))
            for k, v in f.items()}


# ----------------------------------------------------------------------------------------------- Q4: defects -> leads
PAGE_ROWS = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"], ["II", "II", "II", "II"]]


def trace_area(im):
    """bounding box (x0, y0, x1, y1) of the printed WAVEFORMS (1600 px coords): extent of dark, non-red trace ink.
    (The grid often covers the whole page, so it cannot be used.) Rows of a 3x4+II page are ~evenly spaced in it."""
    b, g, r = [im[:, :, i].astype(np.int16) for i in range(3)]
    gray = (b + g + r) / 3
    notred = (r - g) < 40
    thr = min(140, max(70, float(np.percentile(gray[notred], 2)) + 45)) if notred.any() else 100   # faded scans
    ink = ((gray < thr) & notred).astype(np.uint8)
    import cv2
    h, w = ink.shape
    L = max(25, w // 30)                                 # grid lines are long and straight, traces are not
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)) | \
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
    ink = (ink & ~lines.astype(bool)).astype(bool)
    m = max(2, int(0.01 * min(h, w)))                   # page frame / scan edges
    ink[:m], ink[-m:], ink[:, :m], ink[:, -m:] = False, False, False, False
    if ink.mean() < 1e-4:
        return 0, 0, w, h
    # rows: a waveform row has ink across nearly the whole width (coverage); handwriting/header text covers part only
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import find_peaks
    band = maximum_filter1d(ink, size=max(3, h // 30), axis=0)
    cov = uniform_filter1d(band.mean(1), max(3, h // 60))
    pk, pr = find_peaks(cov, distance=h // 8, prominence=0.05)
    if len(pk) >= 4:
        c = np.sort(pk[np.argsort(pr["prominences"])[-4:]])
        if np.diff(c).min() > 0.75 * np.diff(c).max():    # even spacing (monitor photo: 0.62 -> rejected), as on a 3x4+II page
            edges = [c[0] - (c[1] - c[0]) / 2] + [(c[i] + c[i + 1]) / 2 for i in range(3)] + [c[3] + (c[3] - c[2]) / 2]
            edges = [int(min(h, max(0, e))) for e in edges]
            # x extent from the full-width rhythm strip (bottom row)
            xs = np.where(ink[edges[3]:edges[4]].any(0))[0]
            if len(xs) > 0.3 * w:
                x0, x1 = int(np.percentile(xs, 0.5)), int(np.percentile(xs, 99.5)) + 1
            else:
                x0, x1 = 0, w
            return (x0, edges[0], x1, edges[4], tuple(edges))
    ys, xs = np.where(ink)
    return (int(np.percentile(xs, 1)), int(np.percentile(ys, 1)), int(np.percentile(xs, 99)) + 1, int(np.percentile(ys, 99)) + 1)

def leads_for_box(box, area):
    """leads whose printed window (3x4+II grid inside `area`) overlaps a defect box (x0, y0, x1, y1)"""
    X0, Y0, X1, Y1 = area[:4]
    W, H = max(1, X1 - X0), max(1, Y1 - Y0)
    edges = area[4] if len(area) > 4 else [Y0 + H * k / 4 for k in range(5)]
    out = []
    for ri, row in enumerate(PAGE_ROWS):
        y0, y1 = edges[ri], edges[ri + 1]
        for ci, lead in enumerate(row):
            x0, x1 = X0 + W * ci / 4, X0 + W * (ci + 1) / 4
            if box[0] < x1 and box[2] > x0 and box[1] < y1 and box[3] > y0 and lead not in out:
                out.append(lead)
    return out


def localise(im, regions, min_frac=0.0005):
    """defect components -> boxes -> affected leads. Only defects large enough to matter (>= 0.05 % of the image)."""
    import cv2
    area = trace_area(im)
    h, w = im.shape[:2]
    found = []
    if len(area) < 5:                                    # the 4 waveform rows were not found: do not guess leads
        return {"trace_area_1600px": list(area), "row_edges_1600px": None, "defects": [], "leads_affected": [],
                "note": "waveform rows not located; defects reported for the whole page only"}
    for kind in ("glare", "stain", "dark_blob"):
        m = regions.get(kind)
        if m is None or not m.any():
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        for i in range(1, n):
            x, y, bw, bh, a = st[i]
            if a < min_frac * h * w or a < 0.2 * bw * bh or bw * bh > 0.5 * h * w:
                continue                                  # too small, not compact (grid/text network), or page-wide
            box = (int(x), int(y), int(x + bw), int(y + bh))
            leads = leads_for_box(box, area)
            if leads:
                found.append({"kind": kind, "box_1600px": list(box), "area_pct": round(float(100 * a / (h * w)), 2), "leads": leads})
    for x1, y1, x2, y2 in regions.get("crease_lines", []):
        box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        leads = leads_for_box(box, area)
        if leads:
            found.append({"kind": "crease", "box_1600px": [int(v) for v in box], "leads": leads})
    found.sort(key=lambda d: -d.get("area_pct", 0))
    return {"trace_area_1600px": list(area[:4]), "row_edges_1600px": list(area[4]) if len(area) > 4 else None, "defects": found[:20],
            "leads_affected": sorted({l for d in found for l in d["leads"]}, key=lambda l: LEAD_ORDER.index(l))}


LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def image_type(f, info):
    """heuristic (task Q5 replaces it with a classifier trained on the EIDB features).
    Rules checked on the EIDB D0 fold-10 features (eval/overnight/j2 + q7_calibrate.py, 2026-10-22):
      digital render  illum_uneven < 1e-4 (all 103 synthetic renders are exactly 0) AND colour (sat_mean >= 3):
                      grayscale scans can also be ~0 but have sat_mean < 3 (52/52) -> v1 called 24/25 of them digital
      camera photo    EXIF camera make/model, else camera-shaped image (>= 8 MP, 4:3 or 16:9, not a PDF)
      screen photo    camera image with a dark surround (dark_blob_frac > 0.05) AND large off-paper area
                      (stain_frac > 0.42; monitor q10 0.43 vs damaged-paper photo q90 0.40)
      moire_score is NOT usable for screens (grid-line harmonics on clean renders), so it is not used.
    """
    if info.get("pdf_mode") == "vector_render":
        return "digital_export", "vector PDF page"
    if info.get("pdf_mode") == "embedded_image" and (info["width"], info["height"]) == (2880, 1560):
        return "digital_export", "ReMeDi/Tricog report: machine-rendered waveform image"
    W, H = info["width"], info["height"]
    ar = max(W, H) / max(1, min(W, H))
    camera = bool(info.get("exif_camera")) or (info.get("pdf_mode") is None and W * H >= 8e6
                                               and (abs(ar - 4 / 3) < 0.03 or abs(ar - 16 / 9) < 0.03))
    if camera:
        if (f.get("dark_blob_frac") or 0) > 0.05 and (f.get("stain_frac") or 0) > 0.42:
            return "screen_photo", "camera image with a large dark off-paper surround (photo of a monitor)"
        return "photo", "camera image" + (f" ({info['exif_camera']})" if info.get("exif_camera") else " (size/aspect)")
    if (f.get("line_angle_std") or 0) > T["angle_std_caution"] or (f.get("illum_uneven") or 0) > T["illum_caution"]:
        return "photo", "perspective or uneven lighting"
    il = f.get("illum_uneven")
    if il is not None and il < 1e-4 and (f.get("sat_mean") or 0) >= 3 and (f.get("contrast") or 0) >= 170:
        return "digital_export", "perfectly uniform coloured background (computer-rendered image)"
    return "scan", "flat, evenly lit page (scan or scanned PDF)"


def rate(f, typ, loc=None):
    """pure rules: features (+ image type, + Q4 localisation) -> grade, findings, advice. Re-usable offline (Q7)."""
    loc = loc or {"defects": []}
    by_kind = {}
    for d in loc["defects"]:
        by_kind.setdefault(d["kind"], [])
        by_kind[d["kind"]] += [l for l in d["leads"] if l not in by_kind[d["kind"]]]
    grade, findings, advice = "GOOD", [], set()

    def up(level, reason, adv=None, kind=None):
        nonlocal grade
        if ORDER[level] > ORDER[grade]:
            grade = level
        leads = by_kind.get(kind, []) if kind else []
        if leads:
            reason = f"{reason}, over lead(s) {', '.join(leads)}"
        findings.append({"level": level, "reason": reason, "leads": leads})
        if adv:
            advice.add(adv)

    num = lambda k: f.get(k) if f.get(k) is not None else float("nan")
    s = num("sharpness")
    if s < T["sharp_review"]:
        up("REVIEW", f"image is blurred (sharpness {s:.0f})", "Hold the camera steady and focus on the ECG.")
    elif s < T["sharp_caution"]:
        up("CAUTION", f"image is slightly blurred (sharpness {s:.0f})", "Hold the camera steady and focus on the ECG.")
    gb = num("glare_blob")
    if gb > T["glare_blob_review"]:
        up("REVIEW", f"glare spot covers {100 * gb:.1f}% of the image", "Avoid direct light or flash reflecting on the paper.", "glare")
    elif gb > T["glare_blob_caution"]:
        up("CAUTION", f"small glare spot ({100 * gb:.2f}% of the image)", "Avoid direct light or flash reflecting on the paper.", "glare")
    il = num("illum_uneven")
    if il > T["illum_review"]:
        up("REVIEW", f"strongly uneven lighting / shadows ({il:.2f})", "Use even lighting without shadows across the page.")
    elif il > T["illum_caution"]:
        up("CAUTION", f"uneven lighting ({il:.2f})", "Use even lighting without shadows across the page.")
    if num("contrast") < T["contrast_review"]:
        up("REVIEW", f"very low contrast / faded print ({num('contrast'):.0f})")
    st = num("stain_frac") if typ != "screen_photo" else 0.0   # on a screen photo the dark bezel/desk is not a stain
    db = num("dark_blob_frac") if typ != "screen_photo" else 0.0
    if st > T["stain_review"]:
        up("REVIEW", f"stains or discoloured areas cover {100 * st:.0f}% of the page", None, "stain")
    elif st > T["stain_caution"]:
        up("CAUTION", f"stains or discoloured areas ({100 * st:.0f}% of the page)", None, "stain")
    if db > T["dark_blob_review"]:
        up("REVIEW", f"dark spots/marks cover {100 * db:.1f}% of the page (may hide or mimic waveform)",
           "Remove objects (fingers, pens) from the page; use a clean copy if the paper is marked.", "dark_blob")
    elif db > T["dark_blob_caution"]:
        up("CAUTION", f"dark spots/marks ({100 * db:.2f}% of the page)", None, "dark_blob")
    cr = num("crease_score")
    if cr > T["crease_review"]:
        up("REVIEW", f"folds or creases detected (score {cr:.1f})", "Flatten the paper before capturing.", "crease")
    elif cr > T["crease_caution"]:
        up("CAUTION", f"possible fold or crease (score {cr:.1f})", "Flatten the paper before capturing.", "crease")
    sd = f.get("line_angle_std")
    if sd is not None and sd > T["angle_std_review"]:
        up("REVIEW", f"strong perspective / curled paper (line-angle spread {sd:.1f} deg)",
           "Photograph the page straight from above with the paper flat.")
    elif sd is not None and sd > T["angle_std_caution"]:
        up("CAUTION", f"perspective / paper curl (line-angle spread {sd:.1f} deg)",
           "Photograph the page straight from above with the paper flat.")
    if f.get("skew_deg") is not None and abs(f["skew_deg"]) > T["skew_caution"]:
        up("CAUTION", f"page tilted {f['skew_deg']:+.1f} deg (auto-corrected by the digitizer)")
    # Q4: a single local defect over the waveform matters even when the page-wide fraction is small
    reported = {k for fd in findings for k in ("glare", "stain", "dark_blob") if fd["leads"] and fd["leads"] == by_kind.get(k)}
    names = {"glare": "glare spot", "stain": "stain", "dark_blob": "dark spot/mark"}
    for d in loc["defects"]:
        lim = 0.1 if d["kind"] == "dark_blob" else 0.3      # % of page; ink blots / fingers matter when small
        if d["kind"] in names and d["kind"] not in reported and d.get("area_pct", 0) >= lim:
            reported.add(d["kind"])
            up("CAUTION", f"local {names[d['kind']]} ({d['area_pct']}% of the page)", None, d["kind"])
    # type-based accuracy prior (test-set evidence, see module docstring)
    prior = {"digital_export": "GOOD", "scan": "REVIEW", "photo": "REVIEW", "screen_photo": "REVIEW"}[typ]
    if ORDER[prior] > 0:
        typ_acc = {"scan": "~57/100", "photo": "~53/100", "screen_photo": "~56/100"}[typ]   # E3, EIDB fold 10, 95 % CI +-2-6
        up(prior, f"{typ.replace('_', ' ')}: reconstructions from this kind of image average {typ_acc} signal accuracy "
                  "on the test set (digital exports ~85/100); peak amplitudes and fine waveform detail may be "
                  "inaccurate")   # (QRS/PR timing is accurate at full resolution: median QRS +4 ms, PR 0 ms; 2026-10-25)
    if typ in ("photo", "screen_photo"):
        advice.add("If available, use the original PDF/digital export from the ECG machine instead of a photo.")
    return grade, findings, sorted(advice)


def assess_image(path):
    t0 = time.time()
    im, info = load_image(path)
    regions = {}
    f = features_from_array(im, regions)
    typ, typ_why = image_type(f, info)
    if typ == "screen_photo":                      # bezel/desk around a screen are not stains or spots
        regions.pop("stain", None), regions.pop("dark_blob", None)
    loc = localise(im, regions)
    grade, findings, advice = rate(f, typ, loc)
    return {"image_type": typ, "image_type_how": typ_why, "grade": grade, "reasons": [x["reason"] for x in findings],
            "findings": findings, "recapture_advice": advice, "features": f, "localisation": loc, "image_info": info,
            "seconds": round(time.time() - t0, 2),
            "thresholds_status": "provisional; type rules checked on EIDB fold-10 features (Q7), thresholds being calibrated"}


if __name__ == "__main__":
    import json
    import sys
    for p in sys.argv[1:]:
        r = assess_image(p)
        print(p.split("/")[-1][:28].ljust(28), r["image_type"].ljust(14), r["grade"].ljust(8), f"{r['seconds']}s",
              json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["features"].items()}))
        for x in r["reasons"]:
            print("      -", x)
