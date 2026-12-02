#!/usr/bin/env python
"""Digitize and check MANY ECGs in one go, on this computer. The simplest way to use the package.

    python run_batch.py <input folder> [--layout auto|tricog|standard] [--out results] [--device auto|cpu|cuda]

Put the ECGs in one folder:
    my_ecgs/
      patient1.pdf                 <- ECG image/PDF
      patient1.json                <- its original digital signal (optional): same name, .json / .hea(+.dat) / .csv
      photo2.jpg                   <- no original next to it -> image check only
      scan3.png
For every .pdf / .jpg / .jpeg / .png in the folder:
    * digitize it  -> results/<name>/<name>_digitized.json
    * image check  -> Dice (trace vs ink)            -> <name>_dice_overlay.png, <name>_dice.json
    * signal check -> SNR vs the original, if found  -> <name>_overlay.png, <name>_metrics.json, ...
One table for all files: results/SUMMARY.csv. A file that fails is reported and skipped; the rest continue.
The models load once, so each file after the first is faster.
"""
import argparse
import csv
import glob
import os
import sys
import time
import traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXT = (".pdf", ".jpg", ".jpeg", ".png")
ORIG_EXT = (".json", ".hea", ".csv")


def find_original(img, originals_dir=None):
    stem = os.path.splitext(os.path.basename(img))[0]
    for d in [os.path.dirname(img)] + ([originals_dir] if originals_dir else []):
        for suffix in ("", "_original", "_true_signal", "_signal"):
            for ext in ORIG_EXT:
                p = os.path.join(d, stem + suffix + ext)
                if os.path.isfile(p):
                    return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with ECG images/PDFs (and optional original signal files)")
    ap.add_argument("--layout", default="auto", choices=["auto", "tricog", "standard"])
    ap.add_argument("--out", default=os.path.join(HERE, "results"), help="output folder (default: results)")
    ap.add_argument("--originals", help="optional second folder to look for original signal files")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--resolution", default="auto", choices=["auto", "2000", "3000"])
    ap.add_argument("--decoder", default="gated", choices=["gated", "colmean"])
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(os.path.abspath(a.folder), "*")) if f.lower().endswith(EXT))
    if not files:
        sys.exit(f"No .pdf/.jpg/.jpeg/.png files found in {a.folder}")
    out_root = os.path.abspath(a.out); os.makedirs(out_root, exist_ok=True)

    import digitize_ecg as DZ
    from ecg_compare.dice import dice_check
    from ecg_compare.cli import run_comparison

    rows = []
    print(f"{len(files)} ECG file(s) found. Loading the model on first use...", flush=True)
    for i, img in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(img))[0]
        out = os.path.join(out_root, name); os.makedirs(out, exist_ok=True)
        orig = find_original(img, a.originals)
        row = dict(file=os.path.basename(img), original=os.path.basename(orig) if orig else "", status="ok")
        print(f"\n[{i}/{len(files)}] {os.path.basename(img)}  (original: {row['original'] or 'none -> image check only'})", flush=True)
        t0 = time.time()
        try:
            args = SimpleNamespace(image=img, out=os.path.join(out, f"{name}_digitized.json"), layout=a.layout, model="finetuned",
                                   reference=None, decoder=a.decoder, device=a.device, resolution=a.resolution,
                                   save_geometry=os.path.join(out, f"{name}_geometry.npz"), no_plot=True, no_postproc=False,
                                   full_grid=False)
            doc, _, _ = DZ.run(args)
            row.update(layout=doc["layout"]["template"], quality=doc["quality"].get("overall_grade"),
                       device=doc["model"]["device"], seconds_digitize=round(time.time() - t0, 1))
            D = dice_check(args.save_geometry, out, name, verbose=False)["summary"]
            row.update(dice=D["dice"], dice_grade=D["grade"], peak_recall=D["peak_recall"], poor_leads=" ".join(D["poor_leads"]))
            print(f"   digitized in {row['seconds_digitize']} s | Dice {D['dice']} ({D['grade']})"
                  + (f" | poor leads: {row['poor_leads']}" if row["poor_leads"] else ""), flush=True)
            if orig:
                M = run_comparison(orig, args.out, out, name, verbose=False)["summary"]
                row.update(mean_snr_db=M["mean_snr_db"], snr_grade=M["grade"], signal_accuracy=M["signal_accuracy"],
                           amplitude_ratio=M["mean_amplitude_ratio"], worst_lead=M["worst_lead"])
                print(f"   SNR {M['mean_snr_db']} dB ({M['grade']}) | amplitude ratio {M['mean_amplitude_ratio']} | worst lead {M['worst_lead']}", flush=True)
        except SystemExit as e:                      # e.g. UNSUPPORTED LAYOUT
            row.update(status="failed", error=str(e)[:300]); print(f"   FAILED: {str(e)[:300]}", flush=True)
        except Exception as e:  # noqa: BLE001
            row.update(status="failed", error=f"{type(e).__name__}: {e}"[:300]); print(f"   FAILED: {row['error']}", flush=True)
            traceback.print_exc(limit=2)
        rows.append(row)
        cols = ["file", "original", "status", "layout", "quality", "device", "seconds_digitize", "dice", "dice_grade",
                "peak_recall", "poor_leads", "mean_snr_db", "snr_grade", "signal_accuracy", "amplitude_ratio", "worst_lead", "error"]
        with open(os.path.join(out_root, "SUMMARY.csv"), "w", newline="", encoding="utf-8") as f:   # rewritten after each file
            w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\nDone: {ok}/{len(rows)} files OK. Summary table: {os.path.join(out_root, 'SUMMARY.csv')}")


if __name__ == "__main__":
    main()
