#!/usr/bin/env python
"""One test = digitize one ECG image/PDF locally, then check its accuracy. Works on Windows, Linux and macOS.

    python run_test.py <input image or PDF> [original signal | -] [layout] [output folder] [options]

    input image   .pdf / .jpg / .jpeg / .png of a 12-lead ECG (3x4 + lead II rhythm strip, 25 mm/s, 10 mm/mV)
    original      true digital ECG of the same recording (ReMeDi/Tricog .json, WFDB .hea, simple .json, .csv)
                  -> SNR check + Dice check.  "-" or left out -> Dice check only (image-only)
    layout        auto (default) | tricog (ReMeDi/Tricog report or a photo of one) | standard (other machines)
    output folder default: results/<input file name>

    options       --device auto|cpu|cuda      (auto = CUDA GPU if available, else CPU)
                  --resolution auto|2000|3000 (auto = 3000 on GPU, 2000 on CPU; 3000 on CPU needs ~8 GB free RAM)
                  --decoder gated|colmean     (gated = peak fix, default; colmean = old decoder, for comparison)
Nothing is sent anywhere: the models run on this computer.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = (".pdf", ".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("original", nargs="?", default="-")
    ap.add_argument("layout", nargs="?", default="auto", choices=["auto", "tricog", "standard"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--resolution", default="auto", choices=["auto", "2000", "3000"])
    ap.add_argument("--decoder", default="gated", choices=["gated", "colmean"])
    a = ap.parse_args()
    img = os.path.abspath(a.image)
    if not os.path.isfile(img):
        sys.exit(f"Input not found: {img}")
    if not img.lower().endswith(EXT):
        sys.exit(f"Unsupported input type '{os.path.splitext(img)[1]}'. Use PDF, JPG/JPEG or PNG.")
    orig = None if a.original in ("-", "", None) else os.path.abspath(a.original)
    if orig and not os.path.exists(orig) and not os.path.exists(orig + ".hea"):
        sys.exit(f"Original signal not found: {orig}")
    name = os.path.splitext(os.path.basename(img))[0]
    out = os.path.abspath(a.out or os.path.join(HERE, "results", name))
    os.makedirs(out, exist_ok=True)
    steps = 3 if orig else 2
    py = sys.executable

    print(f"== 1/{steps} Digitizing {os.path.basename(img)}  (layout: {a.layout}, decoder: {a.decoder}, device: {a.device})", flush=True)
    t0 = time.time()
    with open(os.path.join(out, "digitizer.log"), "w", encoding="utf-8") as log:
        r = subprocess.run([py, os.path.join(HERE, "digitize_ecg.py"), img, "--layout", a.layout, "--decoder", a.decoder,
                            "--device", a.device, "--resolution", a.resolution, "--no-plot",
                            "--out", os.path.join(out, f"{name}_digitized.json"),
                            "--save-geometry", os.path.join(out, f"{name}_geometry.npz")],
                           stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    if r.returncode != 0:
        tail = open(os.path.join(out, "digitizer.log"), encoding="utf-8", errors="replace").read().strip().splitlines()[-6:]
        msg = "\n   ".join(tail)
        if "UNSUPPORTED LAYOUT" in msg:
            sys.exit(f"Digitizer stopped: unsupported layout.\n   {msg}")
        if r.returncode in (-9, 137, 3221225477) or "MemoryError" in msg or "out of memory" in msg.lower():
            sys.exit("Digitizer ran out of memory. Close other programs, or use --resolution 2000 (CPU default).\n   " + msg)
        sys.exit(f"Digitizer FAILED (see {os.path.join(out, 'digitizer.log')}):\n   {msg}")
    print(f"   done in {time.time() - t0:.0f} s -> {os.path.join(out, name + '_digitized.json')}", flush=True)

    print(f"== 2/{steps} Image check: digitized trace vs the ink on the image (Dice)", flush=True)
    r = subprocess.run([py, "-m", "ecg_compare.dice", "--geometry", os.path.join(out, f"{name}_geometry.npz"),
                        "--out", out, "--name", name], cwd=HERE)
    if r.returncode != 0:
        sys.exit("Dice check failed (see the error above).")

    if orig:
        print("== 3/3 Signal check: digitized vs the original digital ECG (SNR)", flush=True)
        r = subprocess.run([py, "-m", "ecg_compare", "--original", orig, "--digitized",
                            os.path.join(out, f"{name}_digitized.json"), "--out", out, "--name", name], cwd=HERE)
        if r.returncode != 0:
            sys.exit("SNR check failed (see the error above).")
    else:
        print("(no original signal given: SNR check skipped)")
    print(f"\nAll outputs: {out}")


if __name__ == "__main__":
    main()
