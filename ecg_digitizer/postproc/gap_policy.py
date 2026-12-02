"""P8: gap policy for unread samples (failures F10, F11).

- Gaps up to `max_fill_ms` (default **4 ms = 2 samples**) inside a lead are filled by linear interpolation.
  20 ms was tested and rejected: a 20 ms hole between two baseline-level neighbours can be exactly where a sharp QRS
  peak was lost, and a straight fill would HIDE a missing peak (monitor photo: -0.15 dB). 4 ms cannot contain a peak.
- Longer gaps stay null ("could not be read"). They are never invented; the quality checks count them.
- Only in smooth segments: if the neighbours differ by >= 0.2 mV (steep QRS edge) a straight line would cut the
  peak (tested: -0.15 dB on a monitor photo), so the gap stays null.
- Gaps touching the start/end of a lead window are left as they are (no extrapolation).
"""
from __future__ import annotations

import copy

import numpy as np

FS = 500


def fill_short_gaps(doc, max_fill_ms=4, max_step_uV=200):
    out = copy.deepcopy(doc)
    lim = int(max_fill_ms * FS / 1000)
    rep = {}
    for lead, L in out["leads"].items():
        x = np.array([np.nan if v is None else v for v in L["samples_uV"]], float)
        fin = np.isfinite(x)
        if fin.all() or fin.sum() < 2:
            continue
        n, i, filled, kept = len(x), 0, 0, 0
        while i < n:
            if fin[i]:
                i += 1
                continue
            j = i
            while j < n and not fin[j]:
                j += 1
            length = j - i
            smooth = i > 0 and j < n and abs(x[j] - x[i - 1]) < max_step_uV   # not across a steep QRS edge
            if i > 0 and j < n and length <= lim and smooth:   # interior short gap in a smooth segment -> linear fill
                x[i:j] = np.interp(np.arange(i, j), [i - 1, j], [x[i - 1], x[j]])
                filled += 1
            else:
                kept += 1
            i = j
        if filled:
            L["samples_uV"] = [None if not np.isfinite(v) else round(float(v), 1) for v in x]
            L["coverage"] = round(float(np.isfinite(x).mean()), 4)
        if filled or kept:
            rep[lead] = {"short_gaps_filled": filled, "long_gaps_kept_null": kept}
    out.setdefault("postprocessing", []).append({"step": "P8_gap_policy", "max_fill_ms": max_fill_ms, "leads": rep})
    return out, rep
