"""Load ECG signals into one common form: a (12, 5000) float array in microvolts (uV), 500 Hz, 10 s,
lead order I, II, III, aVR, aVL, aVF, V1..V6, NaN where a lead has no data.

Supported inputs
  * digitized JSON   - output of the digitizer (digitize_ecg.py): {"leads": {"I": {"start_s", "samples_uV"}, ...}}
  * ReMeDi / Tricog request JSON - {"DataFormat": {"ECG": [Time, I, II, ...]}, "Data": {"ECG": [[t_ms, mV...], ...]}}
  * WFDB record      - .hea + .dat (format 16 or 212 read natively; other formats via the `wfdb` package if installed)
  * simple JSON      - {"fs": 500, "units": "uV" | "mV", "leads": {"I": [...], "II": [...], ...}}
  * CSV              - header row with lead names (optional first column "time"), values in mV unless the file name
                       contains "uv"
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
N = 5000


def norm_lead(name: str) -> str | None:
    n = str(name).strip()
    u = n.upper().replace("LEAD", "").replace(" ", "").replace("_", "")
    m = {"I": "I", "II": "II", "III": "III", "AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}
    if u in m:
        return m[u]
    if u.startswith("V") and u[1:].isdigit() and 1 <= int(u[1:]) <= 6:
        return f"V{int(u[1:])}"
    return None


def _resample(x: np.ndarray, fs: float) -> np.ndarray:
    """1-D resample to 500 Hz (linear interpolation; inputs are usually already 500 Hz)."""
    if abs(fs - FS) < 1e-9:
        return x
    t_old = np.arange(len(x)) / fs
    t_new = np.arange(int(round(len(x) * FS / fs))) / FS
    return np.interp(t_new, t_old, x)


def _place(out: np.ndarray, lead: str, x_uV: np.ndarray, start: int = 0):
    if lead not in LEADS:
        return
    x = np.asarray(x_uV, float)[: max(0, N - start)]
    out[LEADS.index(lead), start:start + len(x)] = x


# --------------------------------------------------------------------------------------------- readers
def load_digitized_json(path: str) -> np.ndarray:
    d = json.load(open(path))
    out = np.full((12, N), np.nan)
    for name, L in d["leads"].items():
        lead = norm_lead(name)
        if not lead or not L or L.get("samples_uV") is None:
            continue
        x = np.array([np.nan if v is None else v for v in L["samples_uV"]], float)
        _place(out, lead, x, int(round(float(L.get("start_s", 0)) * FS)))
    return out


def load_remedi_json(path: str) -> np.ndarray:
    d = json.load(open(path))
    cols = d["DataFormat"]["ECG"]
    a = np.asarray(d["Data"]["ECG"], float)
    fs = FS
    if str(cols[0]).lower().startswith("time"):
        dt = np.median(np.diff(a[:, 0]))
        fs = 1000.0 / dt if dt > 0 else FS
    out = np.full((12, N), np.nan)
    for k, name in enumerate(cols):
        lead = norm_lead(name)
        if lead:
            _place(out, lead, _resample(a[:, k] * 1000.0, fs))     # mV -> uV
    return out


def load_simple_json(path: str) -> np.ndarray:
    d = json.load(open(path))
    fs = float(d.get("fs", FS)); scale = 1.0 if str(d.get("units", "uV")).lower() in ("uv", "µv") else 1000.0
    out = np.full((12, N), np.nan)
    for name, x in d["leads"].items():
        lead = norm_lead(name)
        if lead and isinstance(x, list):
            _place(out, lead, _resample(np.array([np.nan if v is None else v for v in x], float) * scale, fs))
    return out


def load_wfdb(path: str) -> np.ndarray:
    base = path[:-4] if path.endswith((".hea", ".dat")) else path
    lines = [ln.strip() for ln in open(base + ".hea") if ln.strip() and not ln.startswith("#")]
    rec = lines[0].split()
    nsig, fs = int(rec[1]), float(rec[2].split("/")[0])
    sigs = [ln.split() for ln in lines[1:1 + nsig]]
    fmts = {s[1].split("x")[0].split(":")[0].split("+")[0] for s in sigs}
    out = np.full((12, N), np.nan)
    if fmts <= {"16", "212"} and len({s[0] for s in sigs}) == 1:
        raw = open(os.path.join(os.path.dirname(base), sigs[0][0]), "rb").read()
        if fmts == {"16"}:
            v = np.frombuffer(raw, dtype="<i2").astype(float)
        else:                                                    # format 212: 2 x 12-bit samples in 3 bytes
            b = np.frombuffer(raw[: len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
            s1 = b[:, 0] | ((b[:, 1] & 0x0F) << 8); s2 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
            v = np.stack([s1, s2], 1).ravel(); v = np.where(v > 2047, v - 4096, v).astype(float)
        invalid = -32768 if fmts == {"16"} else -2048            # WFDB "no sample" markers
        v = np.where(v == invalid, np.nan, v)
        v = v[: len(v) // nsig * nsig].reshape(-1, nsig)
        for j, s in enumerate(sigs):
            gtxt = s[2] if len(s) > 2 else "200"
            gain = float(gtxt.split("(")[0].split("/")[0]) or 200.0
            base_adc = float(gtxt.split("(")[1].split(")")[0]) if "(" in gtxt else (float(s[4]) if len(s) > 4 else 0.0)
            unit = gtxt.split("/")[1].lower() if "/" in gtxt else "mv"
            scale = {"mv": 1000.0, "uv": 1.0, "µv": 1.0, "v": 1e6}.get(unit, 1000.0)
            lead = norm_lead(s[-1])
            if lead:
                _place(out, lead, _resample((v[:, j] - base_adc) / gain * scale, fs))
        return out
    import wfdb                                                  # other formats: needs `pip install wfdb`
    r = wfdb.rdrecord(base)
    for j, (name, unit) in enumerate(zip(r.sig_name, r.units)):
        lead = norm_lead(name)
        if lead:
            scale = {"mv": 1000.0, "uv": 1.0, "µv": 1.0, "v": 1e6}.get((unit or "mV").lower(), 1000.0)
            _place(out, lead, _resample(r.p_signal[:, j] * scale, r.fs))
    return out


def load_csv(path: str) -> np.ndarray:
    rows = list(csv.reader(open(path)))
    hdr = rows[0]; data = np.array([[float(c) if c not in ("", "nan", "NaN") else np.nan for c in r] for r in rows[1:]])
    scale = 1.0 if "uv" in os.path.basename(path).lower() else 1000.0
    fs = FS
    if hdr[0].strip().lower().startswith("time"):
        dt = np.nanmedian(np.diff(data[:, 0]))
        fs = 1000.0 / dt if dt > 1 else 1.0 / dt              # ms or s
    out = np.full((12, N), np.nan)
    for k, name in enumerate(hdr):
        lead = norm_lead(name)
        if lead:
            _place(out, lead, _resample(data[:, k] * scale, fs))
    return out


def load_any(path: str) -> np.ndarray:
    """Detect the format and return (12, 5000) uV."""
    p = path.lower()
    if p.endswith((".hea", ".dat")) or (not os.path.splitext(p)[1] and os.path.exists(path + ".hea")):
        return load_wfdb(path)
    if p.endswith(".csv"):
        return load_csv(path)
    if p.endswith(".json"):
        d = json.load(open(path))
        if isinstance(d.get("leads"), dict) and any(isinstance(v, dict) and "samples_uV" in v for v in d["leads"].values()):
            return load_digitized_json(path)
        if "DataFormat" in d and "Data" in d:
            return load_remedi_json(path)
        if isinstance(d.get("leads"), dict):
            return load_simple_json(path)
    raise ValueError(f"unrecognised signal file: {path}")
