"""ecg_compare: compare a digitized ECG (from an image/PDF) with the original digital ECG.

    from ecg_compare import load_any, compare, plot_overlay, run_comparison
    report = run_comparison("original.json", "digitized.json", "out_dir")

See README.md for the full tester workflow.
"""
from .io import LEADS, FS, N, load_any, load_digitized_json, load_remedi_json, load_wfdb  # noqa: F401
from .metrics import compare, lead_metrics  # noqa: F401
from .plots import plot_signal, plot_overlay, plot_lead  # noqa: F401
from .cli import run_comparison  # noqa: F401

__version__ = "1.0"
