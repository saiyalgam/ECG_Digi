#!/usr/bin/env python
"""Paper-ECG digitization demo: image / PDF  ->  digital 12-lead ECG JSON (+ plot).

    python digitize_ecg.py IMAGE_OR_PDF [--out OUT.json] [--layout auto|tricog|standard]
                           [--model finetuned|pretrained] [--reference TRUE_SIGNAL] [--no-plot] [--full-grid]

Inputs : PDF (the embedded ECG image is extracted; otherwise page 1 is rendered at 300 dpi), JPEG, PNG.
Outputs: OUT.json  digital ECG: 12 leads, 500 Hz, microvolts, each lead over the time window printed on the paper
         OUT.png   the 12 reconstructed leads in the printed 3x4 + rhythm layout (red), with the true
                   signal (black) underneath when --reference is given
Optional --reference: the true digital ECG (WFDB .hea/.dat, or a ReMeDi/Tricog request .json) -> the JSON also
         gets accuracy metrics (SNR dB, signal accuracy 0-100, waveform similarity 0-100, RMSE uV) per lead.

Model: Open-ECG-Digitizer (npj Digit Med 2025, CC BY-SA 4.0) with our fine-tuned U-Net (main_v1) and the gated peak
decoder. LOCAL version of the ECG server's demo/digitize_ecg.py: same algorithm and post-processing, everything loaded
from this package (ecg_digitizer/), CPU or CUDA GPU chosen automatically (--device, --resolution).
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import tempfile
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ecg_digitizer import engine as ENGINE  # noqa: E402  (adds the package folders to sys.path)
from ecg_eval.converters import openecg_to_common  # noqa: E402
from ecg_eval.core import FS, LEADS, N, get_template, load_reference, score_record  # noqa: E402
from limb_consistency import project as p1_limb_consistency  # noqa: E402
from rhythm_alignment import align_safe as p2_align  # noqa: E402
from edge_spikes import mask as p6_edge_spikes  # noqa: E402
from gap_policy import fill_short_gaps as p8_gaps  # noqa: E402
from calibration_pulse import check_gain as p5_gain  # noqa: E402
from quality import assess as q_assess  # noqa: E402
from image_quality import assess_image  # noqa: E402

TEMPLATES = {"tricog": "tricog_3x4_II_2p4", "standard": "challenge_3x4_II"}


def prepare_input(path, workdir):
    """Return (image_path, info). PDFs: extract the embedded ECG image (ReMeDi/Tricog reports carry one
    2880x1560 JPEG), else render page 1 at 300 dpi."""
    info = {"input_path": os.path.abspath(path), "input_type": os.path.splitext(path)[1].lower().lstrip(".")}
    info["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if not path.lower().endswith(".pdf"):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        w, h = Image.open(path).size
        info.update(image_width=w, image_height=h, pdf_mode=None)
        return shrink_if_huge(path, info, workdir), info
    import fitz
    doc = fitz.open(path)
    page = doc[0]
    imgs = sorted(page.get_images(full=True), key=lambda im: im[2] * im[3], reverse=True)
    if imgs and imgs[0][2] * imgs[0][3] > 1_000_000:
        x = doc.extract_image(imgs[0][0])
        out = os.path.join(workdir, f"embedded.{x['ext']}")
        open(out, "wb").write(x["image"])
        info.update(image_width=x["width"], image_height=x["height"], pdf_mode="embedded_image")
        out = shrink_if_huge(out, info, workdir)
    else:
        out = os.path.join(workdir, "page1_300dpi.png")
        pix = page.get_pixmap(dpi=300)
        pix.save(out)
        info.update(image_width=pix.width, image_height=pix.height, pdf_mode="rendered_300dpi")
    return out, info


MAX_SIDE = 3300  # ~300 dpi for a letter/A4 page; Open-ECG itself works at <= 3000 px (resample_size)


def shrink_if_huge(path, info, workdir):
    """Very high-resolution scans (e.g. 1200 dpi = 13200 x 10200 px) are downscaled to ~300 dpi before the model:
    Open-ECG resamples to <= 3000 px anyway, and this keeps memory and time down."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    w, h = im.size
    if max(w, h) <= MAX_SIDE:
        return path
    f = MAX_SIDE / max(w, h)
    im.draft("RGB", (int(w * f), int(h * f)))          # fast JPEG decode at reduced size when possible
    im = im.convert("RGB").resize((int(w * f), int(h * f)), Image.LANCZOS)
    out = os.path.join(workdir, "downscaled.png")
    im.save(out)
    info["downscaled_to"] = list(im.size)
    return out


def detect_layout(info, requested):
    if requested != "auto":
        return TEMPLATES[requested], f"set by user ({requested})"
    if info.get("pdf_mode") == "embedded_image" and (info["image_width"], info["image_height"]) == (2880, 1560):
        return TEMPLATES["tricog"], "auto: ReMeDi/Tricog report (embedded 2880x1560 waveform image)"
    return TEMPLATES["standard"], "auto: standard 3x4 + lead II (2.5 s columns, 10 s strip); use --layout tricog for ReMeDi pages"


def save_geometry(gv, path, tpl_id):
    """For the image-only accuracy check (ecg_compare.dice): the straightened page image, the traced pixel path of each
    detected row (y per column, NaN = no trace), the text probability map and the page scale. All in the straightened
    image's pixel coordinates, before conversion to uV."""
    x_offset = int(getattr(SAVE_EXT, "_x_offset", 0)) if SAVE_EXT is not None else 0

    def u8(t):
        x = t.detach().float().squeeze().cpu().numpy()
        x = (x - np.nanmin(x)) / max(1e-6, float(np.nanmax(x) - np.nanmin(x)))
        return (x * 255).round().astype(np.uint8)
    img = u8(gv["aligned"]["image"])                                         # (3, H, W) or (H, W)
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.moveaxis(img, 0, -1)
    lines = gv["signal"]["raw_lines"].detach().float().squeeze().cpu().numpy()
    if lines.ndim == 1:
        lines = lines[None]
    ps = gv["pixel_spacing_mm"]
    np.savez_compressed(path, image=img, lines=lines.astype(np.float32), text_prob=u8(gv["aligned"]["text_prob"]),
                        x_offset=x_offset, px_per_mm=float(ps["average_pixel_per_mm"]), mm_per_px_x=float(ps["x"]), mm_per_px_y=float(ps["y"]),
                        layout_name=str(gv.get("layout_name")), template=str(tpl_id),
                        is_flipped=str(gv["signal"].get("layout_is_flipped")))


SAVE_EXT = None
_DIGITIZERS = {}


def run(a):
    t_start = time.time()
    work = tempfile.mkdtemp(prefix="ecgdemo_")
    img_path, info = prepare_input(a.image, work)
    tpl_id, layout_reason = detect_layout(info, a.layout)
    tpl = get_template(tpl_id)

    key = (a.device, a.resolution, a.model, a.decoder)
    if key not in _DIGITIZERS:                       # load the models once per process (batch mode reuses them)
        _DIGITIZERS[key] = ENGINE.Digitizer(*key)
    dig = _DIGITIZERS[key]
    decoder = dig.decoder
    t0 = time.time()
    try:
        gv, can = dig.run(img_path)
    except ENGINE.UnsupportedLayoutError as e:
        raise SystemExit(f"UNSUPPORTED LAYOUT: {e}")
    t_model = time.time() - t0
    if getattr(a, "save_geometry", None):
        global SAVE_EXT
        SAVE_EXT = dig.wrapper.signal_extractor
        save_geometry(gv, a.save_geometry, tpl_id)
    raw = can.detach().squeeze().cpu().numpy().astype(np.float32)          # (12, Nc) uV over the printed width
    x = openecg_to_common(raw, tpl, mode="template")                         # (12, 5000) uV, NaN = not printed

    leads = {}
    for j, name in enumerate(LEADS):
        wins = tpl["windows"][name]
        t0w, t1w = min(w[0] for w in wins), max(w[1] for w in wins)          # lead II -> full rhythm strip
        i0, i1 = int(round(t0w * FS)), int(round(t1w * FS))
        seg = x[j, i0:i1]
        cov = float(np.isfinite(seg).mean()) if seg.size else 0.0
        leads[name] = {"start_s": t0w, "end_s": t1w, "n_samples": int(i1 - i0), "coverage": round(cov, 4),
                       "samples_uV": [None if not np.isfinite(v) else round(float(v), 1) for v in seg]}

    covs = [leads[l]["coverage"] for l in LEADS]
    flags = []
    if min(covs) < 0.9:
        flags.append(f"low coverage on {[l for l in LEADS if leads[l]['coverage'] < 0.9]}")
    if bool(gv.get("is_flipped", False)):
        flags.append("image was upside down (auto-corrected)")
    doc = {
        "schema_version": "0.1-demo",
        "created_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "source": info,
        "layout": {"template": tpl_id, "how": layout_reason, "description": tpl["description"],
                   "paper_speed_mm_s": tpl["speed_mm_s"], "gain_mm_mV": tpl["gain_mm_mV"],
                   "printed_span_s": tpl["span_s"], "openecg_layout_match": gv.get("layout_name")},
        "model": {"digitizer": "Open-ECG-Digitizer", "segmentation_weights":
                  ("fine-tuned main_v1 (step 22,500)" if a.model == "finetuned" else "Open-ECG pretrained 07072025"),
                  "device": dig.hw["device"], "hardware": dig.hw, "resample_size": dig.hw["resample_size"],
                  "seconds_model": round(t_model, 2), "seconds_total": None, "decoder": decoder,
                  "runtime": "local package ecg_digitizer_local_v4"},
        "signal": {"sampling_rate_hz": FS, "units": "uV", "lead_order": LEADS, "record_duration_s": N / FS,
                   "time_origin": "t = 0 at the left edge of the printed trace area",
                   "note": "Each lead covers only the window printed on paper (3x4: 2.4-2.5 s per lead; lead II "
                           "= full rhythm strip). Unknown samples are null."},
        "leads": leads,
        "quality": {"mean_coverage": round(float(np.mean(covs)), 4), "flags": flags},
        "not_included_yet": ["OCR header fields", "AI interpretation"],
    }
    # P1 (limb-lead physics: safe gap filling / projection, flags time shifts) + Q1/Q2 (quality grade + disclaimer)
    p1_report = None
    if not a.no_postproc:
        doc, p5_report = p5_gain(doc, img_path)
        doc, p6_report = p6_edge_spikes(doc)
        doc, p8_report = p8_gaps(doc)
        doc, p2_report = p2_align(doc)
        doc, p1_report = p1_limb_consistency(doc)
    x = np.full((12, N), np.nan)
    for j, name in enumerate(LEADS):
        L = doc["leads"][name]
        i0 = int(round(L["start_s"] * FS))
        seg = np.array([np.nan if v is None else v for v in L["samples_uV"]], float)
        x[j, i0:i0 + len(seg)] = seg[: N - i0]
    img_report = image_check(a.image)
    q = q_assess(doc, p1_report, img_report)
    q["mean_coverage"] = round(float(np.mean([doc["leads"][l]["coverage"] for l in LEADS])), 4)
    q["flags"] = flags
    q["image_check"] = img_report
    doc["quality"] = q
    doc["disclaimer"] = q["disclaimer"]
    if a.full_grid:
        doc["signal"]["full_grid_12x5000_uV"] = [[None if not np.isfinite(v) else round(float(v), 1) for v in row]
                                                for row in x]

    ref = None
    if a.reference:
        kind = "tricog_json" if a.reference.lower().endswith(".json") else "wfdb"
        ref = load_reference(a.reference, kind)
        rows, rec = score_record(ref, x, tpl)
        acc = lambda s: None if s is None or not np.isfinite(s) else round(max(0.0, 100 * (1 - 10 ** (-s / 20))), 1)
        per = {}
        for r in rows:
            s, rr = r.get("ch24_snr_fixed"), r.get("pearson_r")
            per[r["lead"]] = {"snr_db": None if s is None or not np.isfinite(s) else round(float(s), 2),
                              "signal_accuracy_0_100": acc(s),
                              "waveform_similarity_0_100": None if rr is None or not np.isfinite(rr) else round(100 * float(rr), 1),
                              "rmse_uV": None if not np.isfinite(r.get("rmse_uV", np.nan)) else round(float(r["rmse_uV"]), 1)}
        snrs = [v["snr_db"] for v in per.values() if v["snr_db"] is not None]
        sims = [v["waveform_similarity_0_100"] for v in per.values() if v["waveform_similarity_0_100"] is not None]
        mean_snr = float(np.mean(snrs)) if snrs else float("nan")
        doc["accuracy_vs_reference"] = {
            "reference": os.path.abspath(a.reference),
            "definitions": "SNR = 10 log10(sum true^2 / sum (true - reconstructed)^2) per lead over its printed window, "
                           "after a small time shift and constant offset (PhysioNet 2024, scorer bug fixed); "
                           "signal accuracy = 100 x (1 - 10^(-SNR/20)); waveform similarity = 100 x Pearson r.",
            "mean_snr_db": round(mean_snr, 2), "signal_accuracy_0_100": acc(mean_snr),
            "waveform_similarity_0_100": round(float(np.mean(sims)), 1) if sims else None,
            "per_lead": per}

    doc["model"]["seconds_total"] = round(time.time() - t_start, 2)
    out = a.out or os.path.splitext(os.path.basename(a.image))[0] + "_digital_ecg.json"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(doc, open(out, "w"))
    png = None
    if not a.no_plot:
        png = os.path.splitext(out)[0] + ".png"
        plot(x, ref, tpl, png, title=f"{os.path.basename(a.image)}  |  {tpl_id}"
             + (f"  |  signal accuracy {doc['accuracy_vs_reference']['signal_accuracy_0_100']}/100, "
                f"similarity {doc['accuracy_vs_reference']['waveform_similarity_0_100']}/100" if ref is not None else ""))
    return doc, out, png


def image_check(path):
    """Q3 image-level quality + image type; never blocks digitization"""
    try:
        return assess_image(path)
    except Exception as e:  # noqa: BLE001
        return {"image_type": "unknown", "grade": "GOOD", "reasons": [], "error": f"{type(e).__name__}: {e}"[:120]}


def reprocess(a):
    """CPU-only: re-apply post-processing (P1) + quality (Q1/Q2) to an existing output JSON (no model run).
    Uses the raw leads stored in the JSON; re-scores against the reference recorded in it, if any."""
    doc = json.load(open(a.image))
    doc.pop("postprocessing", None)
    tpl = get_template(doc["layout"]["template"])
    src = doc["source"].get("input_path", "")
    if src and os.path.exists(src):
        doc, p5_report = p5_gain(doc, src)
    doc, p6_report = p6_edge_spikes(doc)
    doc, p8_report = p8_gaps(doc)
    doc, p2_report = p2_align(doc)
    doc, p1_report = p1_limb_consistency(doc)
    x = np.full((12, N), np.nan)
    for j, name in enumerate(LEADS):
        L = doc["leads"][name]
        i0 = int(round(L["start_s"] * FS))
        seg = np.array([np.nan if v is None else v for v in L["samples_uV"]], float)
        x[j, i0:i0 + len(seg)] = seg[: N - i0]
    img_report = image_check(src) if src and os.path.exists(src) else None
    q = q_assess(doc, p1_report, img_report)
    q["mean_coverage"] = round(float(np.mean([doc["leads"][l]["coverage"] for l in LEADS])), 4)
    q["flags"] = []
    q["image_check"] = img_report
    doc["quality"] = q
    doc["disclaimer"] = q["disclaimer"]
    ref = None
    if "accuracy_vs_reference" in doc:
        rp = doc["accuracy_vs_reference"]["reference"]
        ref = load_reference(rp, "tricog_json" if rp.lower().endswith(".json") else "wfdb")
        rows, _ = score_record(ref, x, tpl)
        snrs = [r["ch24_snr_fixed"] for r in rows if r.get("ch24_snr_fixed") is not None and np.isfinite(r["ch24_snr_fixed"])]
        m = float(np.mean(snrs)) if snrs else float("nan")
        doc["accuracy_vs_reference"]["mean_snr_db_after_postprocessing"] = round(m, 2)
    out = a.out
    json.dump(doc, open(out, "w"))
    png = None
    if not a.no_plot:
        png = os.path.splitext(out)[0] + ".png"
        plot(x, ref, tpl, png, title=f"{os.path.basename(a.image)} (reprocessed) | quality {q['overall_grade']}")
    return doc, out, png


def plot(x, ref, tpl, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    span = tpl["span_s"]
    t = np.arange(N) / FS
    fig, axes = plt.subplots(4, 1, figsize=(16, 9), sharex=True)
    for r, names in enumerate(rows + [["II"]]):
        ax = axes[r]
        for name in names:
            j = LEADS.index(name)
            w = tpl["windows"][name][0] if r < 3 else max(tpl["windows"][name], key=lambda w: w[1] - w[0])
            m = (t >= w[0]) & (t < w[1])
            if ref is not None:
                ax.plot(t[m], ref[j, m] / 1000, color="black", lw=0.9, label="true" if (r == 0 and name == "I") else None)
            ax.plot(t[m], x[j, m] / 1000, color="red", lw=0.8, alpha=0.85,
                    label="digitized" if (r == 0 and name == "I") else None)
            ax.text(w[0] + 0.05, 0.6, name + (" (rhythm)" if r == 3 else ""), fontsize=10, fontweight="bold")
        for k in range(1, 4):
            ax.axvline(k * span / 4, color="0.7", lw=0.6)
        lim = 1.5
        for arr in ([x] + ([ref] if ref is not None else [])):
            v = np.nanmax(np.abs(arr[[LEADS.index(n) for n in names]])) / 1000 if np.isfinite(arr).any() else 0
            lim = max(lim, min(5.0, 1.1 * float(v)))
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("mV")
        ax.grid(True, color="#f2b8b8", lw=0.4)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("seconds")
    axes[-1].set_xlim(0, span)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="ECG image (JPEG/PNG) or PDF")
    ap.add_argument("--out", help="output JSON path (default: <image name>_digital_ecg.json in the current folder)")
    ap.add_argument("--layout", default="auto", choices=["auto", "tricog", "standard"])
    ap.add_argument("--model", default="finetuned", choices=["finetuned"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="auto = CUDA GPU if available, else CPU")
    ap.add_argument("--resolution", default="auto", choices=["auto", "2000", "3000"],
                    help="internal page resolution: auto = 3000 on GPU, 2000 on CPU (same as the server); 3000 on CPU needs ~8 GB free RAM")
    ap.add_argument("--reference", help="true signal for scoring: WFDB .hea/.dat or ReMeDi/Tricog .json")
    ap.add_argument("--decoder", default="gated", choices=["gated", "colmean"],
                    help="gated (default) = peak-preserving decoder; colmean = original Open-ECG column centroid")
    ap.add_argument("--save-geometry", help="also save page image + traced pixel paths (.npz) for the image-only Dice check")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-postproc", action="store_true",
                    help="save the raw digitizer output (no P5/P6/P8/P2/P1); re-run the JSON through this script to post-process")
    ap.add_argument("--full-grid", action="store_true", help="also include a PTB-XL-style 12x5000 array")
    a = ap.parse_args()
    # the Open-ECG loader changes the working directory, so resolve every user path first
    a.image = os.path.abspath(a.image)
    a.reference = os.path.abspath(a.reference) if a.reference else None
    a.out = os.path.abspath(a.out or os.path.splitext(os.path.basename(a.image))[0] + "_digital_ecg.json")
    if not os.path.exists(a.image):
        raise SystemExit(f"Input not found: {a.image}")
    if a.image.lower().endswith(".json"):
        doc, out, png = reprocess(a)
    else:
        doc, out, png = run(a)
    print(f"\n✔ digital ECG written: {out}" + (f"\n✔ plot written:        {png}" if png else ""))
    print(f"  layout: {doc['layout']['template']}  ({doc['layout']['how']})")
    print(f"  {len(LEADS)} leads @ {FS} Hz, uV; model {doc['model']['seconds_model']} s on {doc['model']['device']}")
    for name in LEADS:
        L = doc["leads"][name]
        print(f"   {name:4s} {L['start_s']:4.1f}-{L['end_s']:4.1f} s  {L['n_samples']:5d} samples  coverage {L['coverage']:.2f}")
    if "accuracy_vs_reference" in doc:
        A = doc["accuracy_vs_reference"]
        print(f"  accuracy vs reference: SNR {A['mean_snr_db']} dB | signal accuracy {A['signal_accuracy_0_100']}/100 | "
              f"waveform similarity {A['waveform_similarity_0_100']}/100")
    Q = doc["quality"]
    print(f"  QUALITY: {Q['overall_grade']}" + ("  -> professional review required" if Q["requires_professional_review"] else ""))
    for r in Q["reasons"][:5]:
        print("   -", r)
    print("  DISCLAIMER:", Q["disclaimer"])


if __name__ == "__main__":
    main()
