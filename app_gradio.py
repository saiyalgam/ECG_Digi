"""ECG Digitizer Tester: Gradio version (for Hugging Face Spaces, free Gradio SDK). Same pipeline as app.py (Streamlit),
run_test.py and run_batch.py.

    python app_gradio.py            -> http://localhost:7860
Password: environment variable / HF Space secret ECG_APP_PASSWORD (login user name: tester). Unset = no login (local use).
"""
import glob
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from types import SimpleNamespace

import gradio as gr
import pandas as pd

try:                                        # Hugging Face ZeroGPU: the GPU is attached only inside @spaces.GPU functions
    import spaces
    GPU = spaces.GPU(duration=120)
except ImportError:                         # local / CPU: no-op decorator
    def GPU(f):
        return f

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LOCK = threading.Lock()                     # one digitization at a time (memory)
_M = {}


def models():
    if not _M:
        import digitize_ecg as DZ
        from ecg_compare.dice import dice_check
        from ecg_compare.cli import run_comparison
        from ecg_digitizer.engine import hardware
        _M.update(DZ=DZ, dice=dice_check, snr=run_comparison, hw=hardware())
    return _M


@GPU
def digitize_one(p, out, stem, layout, decoder):
    """Runs on the GPU (ZeroGPU) or locally. Writes <stem>_digitized.json + _geometry.npz; returns small, picklable info."""
    M = models()
    a = SimpleNamespace(image=p, out=os.path.join(out, f"{stem}_digitized.json"), layout=layout, model="finetuned",
                        reference=None, decoder=decoder, device="auto", resolution="auto",
                        save_geometry=os.path.join(out, f"{stem}_geometry.npz"), no_plot=True, no_postproc=False, full_grid=False)
    t0 = time.time()
    with LOCK:
        doc, _, _ = M["DZ"].run(a)
    return dict(json=a.out, geometry=a.save_geometry, seconds=round(time.time() - t0, 1),
                layout=doc["layout"]["template"], device=doc["model"]["device"])


def find_original(stem, folder):
    for s in ("", "_original", "_true_signal", "_signal"):
        for e in (".json", ".hea", ".csv"):
            p = os.path.join(folder, stem + s + e)
            if os.path.exists(p):
                return p
    return None


def run(ecg_files, orig_files, layout, decoder, progress=gr.Progress()):
    if not ecg_files:
        raise gr.Error("Upload at least one ECG image or PDF.")
    from ecg_compare.dice import dice_check
    from ecg_compare.cli import run_comparison
    work = tempfile.mkdtemp(prefix="ecgapp_")
    ind, outd = os.path.join(work, "in"), os.path.join(work, "results")
    os.makedirs(ind); os.makedirs(outd)
    for f in list(ecg_files) + list(orig_files or []):
        shutil.copy(f, os.path.join(ind, os.path.basename(f)))
    rows, gallery, log = [], [], []
    imgs = [os.path.join(ind, os.path.basename(f)) for f in ecg_files]
    for i, p in enumerate(imgs):
        stem = os.path.splitext(os.path.basename(p))[0]
        orig = find_original(stem, ind)
        progress(i / len(imgs), desc=f"[{i + 1}/{len(imgs)}] digitizing {os.path.basename(p)}...")
        out = os.path.join(outd, stem); os.makedirs(out, exist_ok=True)
        row = dict(file=os.path.basename(p), original=os.path.basename(orig) if orig else "", status="ok")
        try:
            r = digitize_one(p, out, stem, layout, decoder)
            row.update(seconds=r["seconds"], device=r["device"])
            D = dice_check(r["geometry"], out, stem, verbose=False)["summary"]
            row.update(layout=r["layout"], dice=D["dice"], dice_grade=D["grade"], peak_recall=D["peak_recall"],
                       poor_leads=" ".join(D["poor_leads"]))
            gallery.append((os.path.join(out, f"{stem}_dice_overlay.png"),
                            f"{stem}: Dice {D['dice']} ({D['grade']}) - red trace on the image, blue = missed ink"))
            if orig:
                S = run_comparison(orig, r["json"], out, stem, verbose=False)["summary"]
                row.update(mean_snr_db=S["mean_snr_db"], snr_grade=S["grade"], amplitude_ratio=S["mean_amplitude_ratio"],
                           worst_lead=S["worst_lead"])
                gallery.append((os.path.join(out, f"{stem}_overlay.png"),
                                f"{stem}: SNR {S['mean_snr_db']} dB ({S['grade']}) - black original, red digitized"))
            log.append(f"OK  {row['file']}: {row['seconds']} s, Dice {row['dice']}" + (f", SNR {row.get('mean_snr_db')} dB" if orig else ""))
        except SystemExit as e:
            row.update(status="failed", error=str(e)[:300]); log.append(f"FAILED {row['file']}: {str(e)[:300]}")
        except Exception as e:  # noqa: BLE001
            row.update(status="failed", error=f"{type(e).__name__}: {e}"[:300]); log.append(f"FAILED {row['file']}: {row['error']}")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outd, "SUMMARY.csv"), index=False)
    zpath = os.path.join(work, "ecg_results.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(outd, "**", "*"), recursive=True):
            if os.path.isfile(f) and not f.endswith(".npz"):
                z.write(f, os.path.relpath(f, outd))
    progress(1.0, desc="done")
    return df, gallery, zpath, "\n".join(log)


with gr.Blocks(title="ECG Digitizer Tester", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🫀 ECG Digitizer Tester\nUpload ECG images or PDFs → digitized 12-lead ECG + **image check (Dice)** + "
                "**signal check (SNR)** when you also upload the original digital ECG with the **same file name** "
                "(e.g. `report1.pdf` + `report1.json`, or `.hea` + `.dat`, or `.csv`).\n\n"
                "Supported: one page, 3×4 grid + lead II rhythm strip, 25 mm/s, 10 mm/mV. Research tool, not for clinical use. "
                "Upload only public or approved test ECGs.")
    with gr.Row():
        with gr.Column(scale=2):
            ecg = gr.File(label="1. ECG images / PDFs (one or more)", file_count="multiple",
                          file_types=[".pdf", ".jpg", ".jpeg", ".png"])
            orig = gr.File(label="2. Original digital ECGs (optional, same file names)", file_count="multiple",
                           file_types=[".json", ".hea", ".dat", ".csv"])
        with gr.Column(scale=1):
            layout = gr.Radio(["auto", "tricog", "standard"], value="auto", label="Layout",
                              info="tricog = ReMeDi/Tricog (2.4 s columns); standard = other machines (2.5 s)")
            decoder = gr.Radio(["gated", "colmean"], value="gated", label="Decoder", info="gated = peak fix (recommended)")
            btn = gr.Button("▶ Digitize and check", variant="primary")
            gr.Markdown("GPU (ZeroGPU): about 20–60 s per ECG; CPU: about 2–4 min. Dice ≥ 0.97 good · SNR > 10 dB good.")
    summary = gr.Dataframe(label="Summary (one row per ECG)", wrap=True)
    gallery = gr.Gallery(label="Overlays", columns=2, height="auto")
    with gr.Row():
        dl = gr.File(label="Download all results (zip)")
        log = gr.Textbox(label="Log", lines=6)
    btn.click(run, [ecg, orig, layout, decoder], [summary, gallery, dl, log])

if __name__ == "__main__":
    pw = os.environ.get("ECG_APP_PASSWORD")
    demo.queue(default_concurrency_limit=1).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                                                   auth=("tester", pw) if pw else None)
