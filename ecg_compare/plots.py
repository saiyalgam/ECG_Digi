"""Plots on ECG paper (25 mm/s, 10 mm/mV, pink grid):
  plot_signal()   one signal alone (original OR digitized), 12 leads x 10 s
  plot_overlay()  original in BLACK with digitized in RED on top, per lead, SNR in each label
  plot_lead()     one lead, zoomed, overlay + difference trace
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .io import FS, LEADS  # noqa: E402

ROW_MV = 3.0          # vertical space per lead (mV)


def _paper(ax, t_end, n_rows):
    ax.set_xlim(0, t_end); ax.set_ylim(-n_rows * ROW_MV + ROW_MV / 2, ROW_MV / 2)
    for x in np.arange(0, t_end + 1e-9, 0.04):
        ax.axvline(x, color="#f7d4d4" if round(x / 0.04) % 5 else "#eda3a3", lw=0.3 if round(x / 0.04) % 5 else 0.6, zorder=0)
    for y in np.arange(-n_rows * ROW_MV, ROW_MV, 0.1):
        ax.axhline(y, color="#f7d4d4" if round(y / 0.1) % 5 else "#eda3a3", lw=0.3 if round(y / 0.1) % 5 else 0.6, zorder=0)
    ax.set_yticks([]); ax.set_xlabel("time (s)")
    for s in ax.spines.values():
        s.set_visible(False)


def _shift_for(metrics, lead):
    m = (metrics or {}).get("per_lead", {}).get(lead, {})
    return int(round((m.get("shift_ms") or 0) * FS / 1000)), (m.get("offset_uV") or 0.0)


def _apply_alignment(x, shift, off):
    """Move the digitized trace by the alignment found in metrics (for display only)."""
    y = np.full_like(x, np.nan)
    if shift >= 0:
        y[shift:] = x[: len(x) - shift] if shift else x
    else:
        y[:shift] = x[-shift:]
    return y - off


def plot_signal(sig_uV, path, title, color="black", leads=LEADS):
    n = len(leads); t = np.arange(sig_uV.shape[1]) / FS
    fig, ax = plt.subplots(figsize=(16, 1.25 * n + 1)); _paper(ax, 10, n)
    for i, ld in enumerate(leads):
        y0 = -i * ROW_MV
        ax.plot(t, sig_uV[LEADS.index(ld)] / 1000 + y0, color=color, lw=0.9)
        ax.text(0.05, y0 + 0.9, ld, fontsize=10, fontweight="bold")
    ax.set_title(title, loc="left", fontsize=12); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_overlay(ref_uV, dig_uV, path, title, metrics=None, aligned=True, leads=LEADS):
    """Original = black (thick), digitized = red (thin) on top. Grey shading = window that was printed/digitized."""
    n = len(leads); t = np.arange(ref_uV.shape[1]) / FS
    fig, ax = plt.subplots(figsize=(16, 1.25 * n + 1.4)); _paper(ax, 10, n)
    for i, ld in enumerate(leads):
        j = LEADS.index(ld); y0 = -i * ROW_MV
        d = dig_uV[j]
        if aligned and metrics:
            d = _apply_alignment(d, *_shift_for(metrics, ld))
        have = np.isfinite(dig_uV[j])
        if have.any():
            a, b = np.flatnonzero(have)[[0, -1]]
            ax.axvspan(a / FS, b / FS, ymin=0, ymax=1, color="#e9eef3", alpha=0, zorder=0)
            ax.add_patch(plt.Rectangle((a / FS, y0 - ROW_MV / 2), (b - a) / FS, ROW_MV, color="#eef2f6", zorder=0.5))
        ax.plot(t, ref_uV[j] / 1000 + y0, color="black", lw=1.6, zorder=2, label="original" if i == 0 else None)
        ax.plot(t, d / 1000 + y0, color="red", lw=0.8, zorder=3, label="digitized" if i == 0 else None)
        m = (metrics or {}).get("per_lead", {}).get(ld, {})
        lab = ld + (f"   SNR {m['snr_db']:.1f} dB  r={m['similarity']:.0f}%" if m.get("snr_db") is not None else "   not scored")
        ax.text(0.05, y0 + 0.95, lab, fontsize=9.5, fontweight="bold")
    s = (metrics or {}).get("summary", {})
    if s:
        title += f"  |  mean SNR {s['mean_snr_db']} dB ({s['grade']}), accuracy {s['signal_accuracy']}/100, similarity {s['mean_similarity']}/100"
    ax.set_title(title, loc="left", fontsize=11); ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_lead(ref_uV, dig_uV, lead, path, metrics=None):
    j = LEADS.index(lead); t = np.arange(ref_uV.shape[1]) / FS
    d = dig_uV[j]
    if metrics:
        d = _apply_alignment(d, *_shift_for(metrics, lead))
    have = np.isfinite(dig_uV[j])
    a, b = (np.flatnonzero(have)[[0, -1]] / FS) if have.any() else (0, 10)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax.plot(t, ref_uV[j] / 1000, color="black", lw=1.8, label="original")
    ax.plot(t, d / 1000, color="red", lw=0.9, label="digitized")
    ax.set_xlim(a, b); ax.set_ylabel("mV"); ax.grid(color="#f0c0c0", lw=0.4); ax.legend(loc="upper right")
    m = (metrics or {}).get("per_lead", {}).get(lead, {})
    ax.set_title(f"Lead {lead}: SNR {m.get('snr_db')} dB, similarity {m.get('similarity')}%, RMSE {m.get('rmse_uV')} uV, "
                 f"amplitude ratio {m.get('amplitude_ratio')}, shift {m.get('shift_ms')} ms", loc="left", fontsize=10)
    ax2.plot(t, (d - ref_uV[j]) / 1000, color="#7a3cc2", lw=0.8); ax2.axhline(0, color="grey", lw=0.5)
    ax2.set_ylabel("error mV"); ax2.set_xlabel("time (s)"); ax2.grid(color="#eee", lw=0.4)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
