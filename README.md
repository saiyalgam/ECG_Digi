---
title: ECG Digitizer Tester
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 5.29.0
python_version: "3.12"
app_file: app_gradio.py
pinned: false
---
<!-- The block above is read by Hugging Face Spaces (Gradio SDK). GitHub shows it as a small table; leave it. -->

> **Web app:** `python app_gradio.py` (Gradio, used on Hugging Face) or `streamlit run app.py` (see DEPLOY.md). **Command line:** `run_batch.py` / `run_test.py` (below).

# ECG digitizer: local standalone package (v4)

This package runs the full ECG digitization and accuracy check **on your own computer**. It does not need the ECG server, AWS, or the internet once installed. It contains the same model, weights, peak-fix decoder and post-processing as the server, so it reproduces the server's results.

## 1. What you need
| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10/11 64-bit (also Linux, macOS) | Windows 11 |
| Python | 3.11 or 3.12 (64-bit, from python.org) | 3.12 |
| RAM | 8 GB, with about 6 GB free while it runs (close browsers and IDEs) | 16 GB |
| Disk | 3 GB (package 120 MB + Python packages about 2 GB) | 5 GB |
| GPU | not needed | NVIDIA with ≥ 6 GB and a recent driver (optional, about 5× faster) |

**Time per ECG:**
- Digitizing takes about 2–4 minutes on a laptop CPU. On an NVIDIA T4-class GPU it takes about 30–60 seconds.
- The Dice and SNR checks take about 10 seconds.
- The very first run is slower while Windows loads PyTorch.

## 2. Install (once, about 10 minutes)
Open **Command Prompt** in the unzipped `ecg_digitizer_local_v4` folder, then run these commands:
```bat
py -3.12 -m venv .venv
```
```bat
.venv\Scripts\activate
```
```bat
python -m pip install --upgrade pip
```
```bat
pip install -r requirements.txt
```
```bat
python check_install.py
```
`check_install.py` must end with **READY**. It shows whether a GPU (CUDA) or the CPU will be used, and how much RAM is free.

**Optional, NVIDIA GPU:** after the steps above, run this once:
```bat
pip install --force-reinstall torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```
`check_install.py` should then show `device: CUDA`. Without a GPU everything still works, on the CPU.

## 3. Quickest start: a whole folder (batch)
```bat
python run_batch.py samples\batch_example --layout standard
```
Put your ECGs in one folder. Each `.pdf/.jpg/.png` is digitized. If a file with the **same name** and `.json`, `.hea` or `.csv` sits next to it, it is used as the original (Dice + SNR); otherwise you get Dice only. Results go to `results\<name>\` per file, plus **`results\SUMMARY.csv`** with one row per file. The model loads once, so files after the first are faster. The example folder has 3 files: a PNG with a WFDB original, a PDF with a JSON original, and a scan with no original.

## 3b. Run one test
Each time you open a new Command Prompt, run `.venv\Scripts\activate` first.

**A. With the original digital ECG** (gives Dice + SNR). Try the included sample first:
```bat
python run_test.py samples\ptbxl_00057\ecg_image.png samples\ptbxl_00057\00057_hr.hea standard
```
**B. Image only, no original** (gives Dice only):
```bat
python run_test.py samples\eidb_D0_003603\scan.jpeg - standard
```
**C. Your own files:**
```bat
python run_test.py C:\ECGs\report.pdf C:\ECGs\report_original.json tricog
```
`run_test.bat ...` does the same as `python run_test.py ...`.

**Arguments:**
1. **ECG image or PDF** (required): `.pdf`, `.jpg`, `.jpeg` or `.png`.
2. **Original signal** (optional): ReMeDi/Tricog device `.json`, WFDB `.hea` (with its `.dat`), simple JSON `{"fs":500,"units":"uV","leads":{"I":[...]}}`, or CSV with lead-name columns. Use `-` or leave it out if there is none.
3. **Layout:**
   - `tricog` for ReMeDi/Tricog reports and photos of them;
   - `standard` for other machines;
   - `auto` (default) to detect it.
4. **Output folder** (optional): default `results\<input file name>\`.

**Options:**
- `--device auto|cpu|cuda`: auto picks the GPU if PyTorch sees one.
- `--resolution auto|2000|3000`: auto is 3000 on GPU and 2000 on CPU, the same as the server. 3000 on CPU needs about 8 GB free RAM.
- `--decoder gated|colmean`: `gated` is the peak fix (default); `colmean` is the old decoder, for comparison.

## 4. Outputs, in `results\<input file name>\`
| File | What it is |
|---|---|
| `<name>_digitized.json` | **The digitized ECG:** 500 Hz, µV, 12 leads, each with `start_s` and `samples_uV` (null = not readable). Also includes layout, quality grade, decoder and the hardware used. |
| `<name>_dice_overlay.png` | The digitized trace (**red**) drawn on the image. **Blue** = ink missed, **orange** = trace with no ink. |
| `<name>_dice.json` | Image check: Dice, precision, recall, peak recall, per lead and for the page |
| `<name>_geometry.npz` | Straightened page + traced paths (used by the Dice check) |
| `<name>_overlay.png` | *(with an original)* Original **black** + digitized **red**, SNR per lead |
| `<name>_original.png`, `<name>_digitized.png` | *(with an original)* Each signal on its own |
| `<name>_worst_lead.png` | *(with an original)* Zoom on the weakest lead + error trace |
| `<name>_metrics.json`, `<name>_per_lead.csv` | *(with an original)* SNR, accuracy, similarity, RMSE, amplitude ratio, coverage |
| `digitizer.log` | Digitizer messages: look here if a run fails |

**How to read the scores:**
- **Dice:** ≥ 0.97 good, 0.90–0.97 fair, < 0.90 poor (per lead and for the page). Dice checks that the trace was followed. It can't detect a wrong gain, swapped leads or timing errors.
- **SNR (dB):** > 20 excellent, 10–20 good, 5–10 usable, < 5 poor.
- **Amplitude ratio:** 1.00 means the same peak height as the original.

**Expected result on the included sample** (`ptbxl_00057`, layout `standard`, CPU): Dice 0.993, mean SNR 15.22 dB, amplitude ratio 0.924, the same as the ECG server. It took 55 s on a 4-core CPU with 6.1 GB peak RAM. A finished run is in `example_output/ecg_image/`.

## 5. Errors you might see
| Message | Cause and fix |
|---|---|
| `UNSUPPORTED LAYOUT` | Only one-page 3×4 + lead II rhythm-strip ECGs at 25 mm/s, 10 mm/mV are supported. 6×2, 12×1 and multi-strip layouts are not. Also check that the whole page is in the photo. |
| `Digitizer ran out of memory` | Close other programs. Keep `--resolution` at the CPU default (2000). |
| `--device cuda requested, but PyTorch does not see a CUDA GPU` | Install the CUDA build (section 2) or use `--device cpu`. |
| `check_install.py` says MISSING | Re-run `pip install -r requirements.txt` inside the activated `.venv`. |

## 6. What is inside
```
ecg_digitizer_local_v4/
├── run_batch.py                 a whole folder: digitize + Dice (+ SNR when an original sits next to the file) + SUMMARY.csv
├── run_test.py / run_test.bat   one test: digitize -> Dice check -> SNR check (if original given)
├── digitize_ecg.py              digitizer CLI (local copy of the server's demo/digitize_ecg.py)
├── check_install.py             environment check (packages, weights, CPU/GPU, RAM)
├── requirements.txt             exact package versions tested on the server
├── ecg_digitizer/
│   ├── engine.py                loads the models; CPU/GPU detection; gated decoder; layout check
│   ├── configs/openecg_finetuned.yml   inference config (paths/device filled in at run time)
│   ├── openecg/src/             Open-ECG-Digitizer source, unmodified (commit 97a1508): perspective, crop, grid scale,
│   │                            segmentation U-Net, signal extraction, lead identification
│   ├── openecg/weights/         segmentation_unet_finetuned_main_v1.pt (our fine-tuned U-Net) + lead_name_unet (Open-ECG)
│   ├── decoders/p4_decoders.py  gated extremum peak decoder
│   ├── postproc/                calibration-pulse check, edge-spike masking, gap filling, rhythm alignment,
│   │                            limb-lead consistency, quality grade, image check
│   ├── eval/ecg_eval/           layout templates (2.4 s Tricog / 2.5 s standard), signal conversion, scorers
│   └── _stubs/ray               stub for a training-only import in Open-ECG
├── ecg_compare/                 Dice check (dice.py) and SNR comparison (io, metrics, plots, cli)
└── samples/                     public test inputs (PTB-XL, ECG-Image-Database) with original signals
```

**Same processing as the server:**
1. PDF: extract the embedded ECG image (ReMeDi/Tricog: 2880×1560), else render page 1 at 300 dpi. Very large images are reduced to about 3300 px.
2. Open-ECG: perspective detection → crop → grid/pixel-size estimation → U-Net segmentation (fine-tuned main_v1) → gated peak decoder → lead identification (3×4+1R only).
3. Conversion to 500 Hz µV on the 2.4 s (Tricog) or 2.5 s (standard) template.
4. Post-processing: calibration-pulse gain check → edge-spike masking → short-gap filling → rhythm alignment → limb-lead consistency → quality grade.

**Licences:**
- Open-ECG-Digitizer code is under its own LICENSE (in `ecg_digitizer/openecg/`). Its weights are CC BY-SA 4.0.
- The fine-tuned U-Net was trained partly on ECG-Image-Database images (CC BY-ND 4.0).
- Get legal review before any commercial distribution. The samples are PTB-XL (CC BY 4.0) and ECG-Image-Database (CC BY-ND 4.0).
- **Patient data:** do not put patient ECGs or results into this package when sharing it.
