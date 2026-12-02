"""ECG digitizer tester web app (Streamlit). Upload ECG image(s)/PDF(s), optionally with their original digital signal,
and get the digitized ECG + image check (Dice) + signal check (SNR), with downloads.

    streamlit run app.py --server.port 8501
Password: set the environment variable ECG_APP_PASSWORD (if unset, no password is asked, for local use).
Runs the same pipeline as run_test.py / run_batch.py (models load once and stay in memory; one ECG is processed at a time).
"""
import glob
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from types import SimpleNamespace

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXT = ("pdf", "jpg", "jpeg", "png")
ORIG_EXT = ("json", "hea", "dat", "csv")
LOCK = threading.Lock()                       # one digitization at a time (memory)

st.set_page_config(page_title="ECG Digitizer Tester", page_icon="🫀", layout="wide")


# ------------------------------------------------------------------------------------------------ access
def gate():
    pw = os.environ.get("ECG_APP_PASSWORD", "")
    if not pw or st.session_state.get("ok"):
        return
    st.title("ECG Digitizer Tester")
    p = st.text_input("Password", type="password")
    if p and p == pw:
        st.session_state["ok"] = True; st.rerun()
    elif p:
        st.error("Wrong password")
    st.stop()


@st.cache_resource(show_spinner="Loading the digitizer model (first time only)...")
def load():
    import digitize_ecg as DZ
    from ecg_compare.dice import dice_check
    from ecg_compare.cli import run_comparison
    from ecg_digitizer.engine import hardware
    return DZ, dice_check, run_comparison, hardware()


# ------------------------------------------------------------------------------------------------ one ECG
def process(img_path, orig_path, layout, decoder, out, DZ, dice_check, run_comparison):
    name = os.path.splitext(os.path.basename(img_path))[0]
    a = SimpleNamespace(image=img_path, out=os.path.join(out, f"{name}_digitized.json"), layout=layout, model="finetuned",
                        reference=None, decoder=decoder, device="auto", resolution="auto",
                        save_geometry=os.path.join(out, f"{name}_geometry.npz"), no_plot=True, no_postproc=False, full_grid=False)
    t0 = time.time()
    with LOCK:
        doc, _, _ = DZ.run(a)
    t_dig = time.time() - t0
    D = dice_check(a.save_geometry, out, name, verbose=False)
    M = run_comparison(orig_path, a.out, out, name, verbose=False) if orig_path else None
    return dict(name=name, doc=doc, dice=D, snr=M, seconds=round(t_dig, 1), out=out)


def zip_dir(d):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if os.path.isfile(f) and not f.endswith(".npz"):
                z.write(f, os.path.relpath(f, d))
    return buf.getvalue()


def grade_badge(g):
    return {"good": "🟢 good", "excellent": "🟢 excellent", "fair": "🟡 fair", "usable": "🟡 usable", "poor": "🔴 poor"}.get(g, g or "-")


def show(r):
    d, D, M = r["doc"], r["dice"]["summary"], (r["snr"] or {}).get("summary")
    st.subheader(f"📄 {r['name']}")
    c = st.columns(5 if M else 3)
    c[0].metric("Digitized in", f"{r['seconds']} s", d["model"]["device"].upper())
    c[1].metric("Dice (trace vs ink)", D["dice"], grade_badge(D["grade"]), delta_color="off")
    c[2].metric("Peak recall", D["peak_recall"])
    if M:
        c[3].metric("Mean SNR vs original", f"{M['mean_snr_db']} dB", grade_badge(M["grade"]), delta_color="off")
        c[4].metric("Amplitude ratio", M["mean_amplitude_ratio"])
    st.caption(f"Layout: {d['layout']['template']} ({d['layout']['how']}) · quality {d['quality'].get('overall_grade')} · "
               f"decoder: {d['model']['decoder'].split('(')[0]}" + (f" · poor leads: {', '.join(D['poor_leads'])}" if D["poor_leads"] else ""))
    t1, t2, t3 = st.tabs(["Digitized trace on the image (Dice)", "Original vs digitized (SNR)", "Per-lead numbers"])
    with t1:
        st.image(os.path.join(r["out"], f"{r['name']}_dice_overlay.png"),
                 caption="red = digitized trace · blue = ink missed · orange = trace where there is no ink", use_container_width=True)
    with t2:
        if M:
            st.image(os.path.join(r["out"], f"{r['name']}_overlay.png"), caption="black = original · red = digitized",
                     use_container_width=True)
        else:
            st.info("No original signal was uploaded for this ECG, so only the image check (Dice) is available.")
    with t3:
        import pandas as pd
        pl = pd.DataFrame(r["dice"]["per_lead"]).T[["dice", "precision", "recall", "peak_recall", "grade"]]
        if M:
            sn = pd.DataFrame(r["snr"]["per_lead"]).T[["snr_db", "similarity", "amplitude_ratio", "coverage"]]
            pl = pl.join(sn, how="outer")
        st.dataframe(pl, use_container_width=True)
    st.download_button("⬇ Download all results (zip)", zip_dir(r["out"]), file_name=f"{r['name']}_results.zip",
                       mime="application/zip", key=f"dl_{r['name']}")
    st.download_button("⬇ Digitized ECG (JSON)", open(os.path.join(r["out"], f"{r['name']}_digitized.json"), "rb").read(),
                       file_name=f"{r['name']}_digitized.json", mime="application/json", key=f"dj_{r['name']}")
    st.divider()


# ------------------------------------------------------------------------------------------------ page
gate()
st.title("🫀 ECG Digitizer Tester")
st.write("Upload ECG images or PDFs → digitized 12-lead ECG + **image check (Dice)** + **signal check (SNR)** if you also "
         "upload the original digital ECG. Supported: one page, 3×4 grid + lead II rhythm strip, 25 mm/s, 10 mm/mV.")
with st.sidebar:
    st.header("Settings")
    layout = st.radio("Layout", ["auto", "tricog", "standard"], index=0,
                      help="tricog = ReMeDi/Tricog reports (2.4 s columns); standard = other machines (2.5 s); auto = detect")
    decoder = st.radio("Decoder", ["gated", "colmean"], index=0, help="gated = peak fix (default); colmean = old decoder")
    st.caption("Originals are matched to ECGs by **file name**: report1.pdf ↔ report1.json (or .hea + .dat, .csv).")
    st.caption("Research tool, not for clinical use. Upload patient data only if you are authorised to.")

imgs = st.file_uploader("1. ECG images / PDFs (one or more)", type=list(EXT), accept_multiple_files=True)
origs = st.file_uploader("2. Original digital ECGs (optional, same file names)", type=list(ORIG_EXT), accept_multiple_files=True)
go = st.button("▶ Digitize and check", type="primary", disabled=not imgs)

if go and imgs:
    DZ, dice_check, run_comparison, hw = load()
    work = tempfile.mkdtemp(prefix="ecgapp_")
    try:
        ind, outd = os.path.join(work, "in"), os.path.join(work, "out"); os.makedirs(ind); os.makedirs(outd)
        for f in list(imgs) + list(origs or []):
            open(os.path.join(ind, os.path.basename(f.name)), "wb").write(f.getbuffer())
        results, rows = [], []
        prog = st.progress(0.0, text="Starting...")
        for i, f in enumerate(imgs):
            p = os.path.join(ind, os.path.basename(f.name)); stem = os.path.splitext(os.path.basename(f.name))[0]
            orig = next((os.path.join(ind, stem + s + e) for s in ("", "_original", "_true_signal", "_signal")
                         for e in (".json", ".hea", ".csv") if os.path.exists(os.path.join(ind, stem + s + e))), None)
            prog.progress(i / len(imgs), text=f"[{i + 1}/{len(imgs)}] Digitizing {f.name} on {hw['device'].upper()}"
                                               f"{' (with original)' if orig else ''}... about {'30-60 s' if hw['device'] == 'cuda' else '1-4 min'}")
            out = os.path.join(outd, stem); os.makedirs(out, exist_ok=True)
            try:
                r = process(p, orig, layout, decoder, out, DZ, dice_check, run_comparison)
                results.append(r)
                S = (r["snr"] or {}).get("summary") or {}
                rows.append(dict(file=f.name, original=os.path.basename(orig) if orig else "", status="ok",
                                 dice=r["dice"]["summary"]["dice"], dice_grade=r["dice"]["summary"]["grade"],
                                 mean_snr_db=S.get("mean_snr_db"), amplitude_ratio=S.get("mean_amplitude_ratio"),
                                 seconds=r["seconds"]))
            except SystemExit as e:
                rows.append(dict(file=f.name, status="failed", error=str(e)[:300])); st.error(f"{f.name}: {str(e)[:300]}")
            except Exception as e:  # noqa: BLE001
                rows.append(dict(file=f.name, status="failed", error=f"{type(e).__name__}: {e}"[:300]))
                st.error(f"{f.name}: {type(e).__name__}: {e}"[:400])
        prog.progress(1.0, text="Done")
        if len(imgs) > 1:
            import pandas as pd
            st.subheader("Summary"); df = pd.DataFrame(rows); st.dataframe(df, use_container_width=True)
            st.download_button("⬇ SUMMARY.csv", df.to_csv(index=False).encode(), "SUMMARY.csv", "text/csv")
            st.download_button("⬇ All results (zip)", zip_dir(outd), "ecg_results.zip", "application/zip")
            st.divider()
        for r in results:
            show(r)
    finally:
        shutil.rmtree(work, ignore_errors=True)     # uploads and results are not kept on the server after display
