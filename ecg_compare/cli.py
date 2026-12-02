"""Command line:  python -m ecg_compare --original ORIGINAL --digitized DIGITIZED_JSON --out OUT_DIR [--name NAME]

Writes to OUT_DIR:
  <name>_original.png      original signal alone (black)
  <name>_digitized.png     digitized signal alone (red)
  <name>_overlay.png       original BLACK + digitized RED, per-lead SNR in the labels
  <name>_worst_lead.png    zoom on the worst lead with the error trace
  <name>_metrics.json      per-lead and summary metrics
  <name>_per_lead.csv      same per-lead table as CSV
and prints a summary table.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

from .io import LEADS, load_any
from .metrics import compare
from .plots import plot_lead, plot_overlay, plot_signal


def run_comparison(original: str, digitized: str, out_dir: str, name: str | None = None, verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    name = name or os.path.splitext(os.path.basename(digitized))[0].replace("_digitized", "")
    ref = load_any(original); dig = load_any(digitized)
    M = compare(ref, dig)
    M["inputs"] = dict(original=os.path.abspath(original), digitized=os.path.abspath(digitized))
    p = lambda s: os.path.join(out_dir, f"{name}_{s}")  # noqa: E731
    plot_signal(ref, p("original.png"), f"{name}: ORIGINAL digital ECG", color="black")
    plot_signal(dig, p("digitized.png"), f"{name}: DIGITIZED from the image (each lead only where printed)", color="red")
    plot_overlay(ref, dig, p("overlay.png"), f"{name}: original (black) vs digitized (red)", metrics=M)
    if M["summary"]["worst_lead"]:
        plot_lead(ref, dig, M["summary"]["worst_lead"], p("worst_lead.png"), metrics=M)
    json.dump(M, open(p("metrics.json"), "w"), indent=1)
    with open(p("per_lead.csv"), "w", newline="") as f:
        cols = ["lead", "snr_db", "signal_accuracy", "similarity", "rmse_uV", "amplitude_ratio", "coverage", "shift_ms", "offset_uV"]
        w = csv.writer(f); w.writerow(cols)
        for ld in LEADS:
            w.writerow([ld] + [M["per_lead"][ld].get(c) for c in cols[1:]])
    if verbose:
        s = M["summary"]
        print(f"\n{name}: mean SNR {s['mean_snr_db']} dB ({s['grade']}) | signal accuracy {s['signal_accuracy']}/100 | "
              f"similarity {s['mean_similarity']}/100 | amplitude ratio {s['mean_amplitude_ratio']} | worst lead {s['worst_lead']}")
        print(f"{'lead':5} {'SNR dB':>7} {'acc':>6} {'sim%':>6} {'RMSE uV':>8} {'amp':>6} {'cover':>6}")
        for ld in LEADS:
            m = M["per_lead"][ld]
            f_ = lambda v, fmt: ("-" if v is None else format(v, fmt))  # noqa: E731
            print(f"{ld:5} {f_(m['snr_db'], '7.2f')} {f_(m['signal_accuracy'], '6.1f')} {f_(m['similarity'], '6.1f')} "
                  f"{f_(m['rmse_uV'], '8.1f')} {f_(m['amplitude_ratio'], '6.2f')} {f_(m['coverage'], '6.2f')}")
        print(f"outputs in {os.path.abspath(out_dir)}")
    return M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", required=True, help="original digital ECG: ReMeDi .json, WFDB .hea, simple .json or .csv")
    ap.add_argument("--digitized", required=True, help="digitizer output .json (or any supported signal file)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--name", help="prefix for output files")
    a = ap.parse_args()
    run_comparison(a.original, a.digitized, a.out, a.name)


if __name__ == "__main__":
    main()
