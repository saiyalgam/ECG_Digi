"""P4 decoder variants (subclasses of Open-ECG's SignalExtractor). Only how a column's probability mass becomes one
y value changes; region labelling, line merging and layout identification are untouched.

baseline   Open-ECG: probability-weighted centroid per column. At a sharp R/S tip the column holds a vertical
           stroke, so the centroid lands mid-stroke -> peaks are cut (amplitude ratio < 1) and edges are smeared.
extremum   centroid everywhere, EXCEPT in columns that are a local extremum of the centroid trace (within +-w
           columns) and whose stroke is tall (extent > min_extent px): there the stroke's top (local maximum
           voltage, smaller y) or bottom (local minimum voltage) is used. 'Top/bottom' = outermost rows whose
           probability is >= frac x the column maximum (ignores faint halo)."""
import sys
import torch
import torch.nn.functional as F
import os  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "openecg"))
from src.model.signal_extractor import SignalExtractor  # noqa: E402


class ExtremumExtractor(SignalExtractor):
    def __init__(self, w=3, min_extent=3, frac=0.5, **kw):
        super().__init__(**kw)
        self.w, self.min_extent, self.frac = w, min_extent, frac

    def _extract_line_from_region(self, fmap, mask):
        line = super()._extract_line_from_region(fmap, mask)            # centroid (NaN where empty)
        masked = torch.where(mask, fmap, torch.zeros_like(fmap))
        cmax = masked.max(0).values                                      # per column
        strong = masked >= (self.frac * cmax).unsqueeze(0).clamp(min=1e-6)
        strong &= masked > 0
        H = fmap.shape[0]
        pos = torch.arange(H, dtype=torch.float32).view(-1, 1).expand_as(masked)
        top = torch.where(strong, pos, torch.full_like(pos, float("inf"))).min(0).values
        bot = torch.where(strong, pos, torch.full_like(pos, -float("inf"))).max(0).values
        extent = bot - top
        ok = torch.isfinite(line) & torch.isfinite(extent) & (extent > self.min_extent)
        # local extremum of the centroid trace (NaN-safe: fill with +-inf so missing columns never win)
        k = 2 * self.w + 1
        hi = torch.where(torch.isfinite(line), line, torch.full_like(line, float("inf")))
        lo = torch.where(torch.isfinite(line), line, torch.full_like(line, -float("inf")))
        win_min = -F.max_pool1d((-hi).view(1, 1, -1), k, 1, self.w).view(-1)     # smallest y nearby = highest voltage
        win_max = F.max_pool1d(lo.view(1, 1, -1), k, 1, self.w).view(-1)
        is_peak = ok & (line <= win_min + 1e-6)                          # upward peak (y minimum)
        is_trough = ok & (line >= win_max - 1e-6)                        # downward peak (y maximum)
        out = line.clone()
        out[is_peak] = top[is_peak]
        out[is_trough & ~is_peak] = bot[is_trough & ~is_peak]
        return out


class GatedExtremumExtractor(SignalExtractor):
    """N3 step 1 (2026-11-03): the P4 extremum rule, but only where it is physically justified.

    P4 moved EVERY local extremum of the centroid trace to the outer ink edge. That restored QRS peaks (amplitude
    0.86 -> 0.97) but cost 0.1-0.35 dB on real images and Tricog, because (a) small P/T waves and photo noise also
    got pushed to the edge, and (b) the outer edge of the ink overshoots the pen's centre line by half the line
    thickness. Here:
      gate 1  the column's stroke is tall: extent > k_thick x the row's typical line thickness (median extent);
      gate 2  the extremum is prominent: |centroid - local baseline| > prom_mm (rolling median over +-base_mm);
      tip     peak -> top edge + thickness/2, trough -> bottom edge - thickness/2 (never past the centroid's side).
    px_per_mm is set per image by the harness (default 8)."""

    def __init__(self, w=3, frac=0.5, k_thick=2.0, prom_mm=1.0, base_mm=5.0, **kw):
        super().__init__(**kw)
        self.w, self.frac, self.k_thick, self.prom_mm, self.base_mm = w, frac, k_thick, prom_mm, base_mm
        self.px_per_mm = 8.0

    def _extract_line_from_region(self, fmap, mask):
        import numpy as np
        from scipy.ndimage import median_filter
        line = super()._extract_line_from_region(fmap, mask)
        masked = torch.where(mask, fmap, torch.zeros_like(fmap))
        cmax = masked.max(0).values
        strong = (masked >= (self.frac * cmax).unsqueeze(0).clamp(min=1e-6)) & (masked > 0)
        H = fmap.shape[0]
        pos = torch.arange(H, dtype=torch.float32).view(-1, 1).expand_as(masked)
        top = torch.where(strong, pos, torch.full_like(pos, float("inf"))).min(0).values
        bot = torch.where(strong, pos, torch.full_like(pos, -float("inf"))).max(0).values
        extent = (bot - top).numpy()
        ln = line.numpy().astype(np.float64)
        fin = np.isfinite(ln) & np.isfinite(extent)
        if fin.sum() < 20:
            return line
        thick = max(1.0, float(np.median(extent[fin])) + 1.0)          # typical pen thickness in px (flat columns dominate)
        # local baseline: rolling median of the centroid trace (NaN gaps filled with the row median)
        r = max(3, int(round(self.base_mm * self.px_per_mm)))
        base = median_filter(np.where(np.isfinite(ln), ln, np.nanmedian(ln)), size=2 * r + 1, mode="nearest")
        k = 2 * self.w + 1
        hi = torch.where(torch.isfinite(line), line, torch.full_like(line, float("inf")))
        lo = torch.where(torch.isfinite(line), line, torch.full_like(line, -float("inf")))
        win_min = (-F.max_pool1d((-hi).view(1, 1, -1), k, 1, self.w).view(-1)).numpy()
        win_max = F.max_pool1d(lo.view(1, 1, -1), k, 1, self.w).view(-1).numpy()
        tall = fin & (extent + 1.0 > self.k_thick * thick)
        prom = np.abs(ln - base) > self.prom_mm * self.px_per_mm
        is_peak = tall & prom & (ln <= win_min + 1e-6) & (ln < base)      # upward deflection (smaller y)
        is_trough = tall & prom & (ln >= win_max - 1e-6) & (ln > base) & ~is_peak
        out = ln.copy()
        t, b = top.numpy(), bot.numpy()
        out[is_peak] = np.minimum(ln[is_peak], t[is_peak] + thick / 2)
        out[is_trough] = np.maximum(ln[is_trough], b[is_trough] - thick / 2)
        return torch.tensor(out, dtype=line.dtype)


class M1Extractor(ExtremumExtractor):
    """M1: group trace pixels into rows by the network's baseline vote (row + offset_px) instead of by connected
    components, then decode each row on its own. Touching / crossing rows (tall QRS reaching the next row) no longer
    merge, so no ghost peaks (F8, F21) and giant QRS stay whole (F9, F7).
      1. vote histogram over all signal pixels (p > label_thresh) -> row baselines (peaks >= min_gap_mm apart)
      2. per row, a piecewise-linear baseline from the median vote in n_strips vertical strips (residual tilt)
      3. each pixel goes to the row whose baseline is nearest to its vote
      4. per row: column centroid (or, with extremum=True, the P4 extremum rule) of that row's pixels only
    Falls back to Open-ECG's own extractor when the offset map is missing or does not show a clear row structure."""

    def __init__(self, extremum=False, min_gap_mm=6.0, n_strips=8, min_valid=0.6, min_row_cov=0.25, **kw):
        super().__init__(**kw)
        self.min_row_cov = min_row_cov
        self.extremum, self.min_gap_mm, self.n_strips, self.min_valid = extremum, min_gap_mm, n_strips, min_valid
        self.fallback = None  # reason string when the last call fell back to the baseline extractor

    def _line(self, fmap, mask):
        if self.extremum:
            return ExtremumExtractor._extract_line_from_region(self, fmap, mask)
        return SignalExtractor._extract_line_from_region(self, fmap, mask)

    def __call__(self, fmap, off=None, px_per_mm=8.0):
        import numpy as np
        from scipy.ndimage import gaussian_filter1d
        from scipy.signal import find_peaks
        self.fallback = None
        fm = fmap.cpu().float()
        H, W = fm.shape
        sig = (fm > self.label_thresh).numpy()
        if off is None:
            self.fallback = "no offset map"
            return SignalExtractor.__call__(self, fmap)
        o = np.asarray(off, np.float32)
        good = sig & np.isfinite(o)
        if sig.sum() < 100 or good.sum() < self.min_valid * sig.sum():
            self.fallback = f"offset valid on {good.sum()}/{sig.sum()} signal px"
            return SignalExtractor.__call__(self, fmap)
        ys, xs = np.nonzero(good)
        w = fm.numpy()[ys, xs]
        vote = ys + o[ys, xs]
        hist = np.bincount(np.clip(np.round(vote), 0, H - 1).astype(int), weights=w, minlength=H)
        hist = gaussian_filter1d(hist, max(1.0, 0.4 * px_per_mm))
        peaks, _ = find_peaks(hist, distance=max(3, int(self.min_gap_mm * px_per_mm)), height=0.08 * hist.max())
        if len(peaks) < 2:
            self.fallback = f"{len(peaks)} vote peaks"
            return SignalExtractor.__call__(self, fmap)
        # piecewise-linear baseline per row: median vote of the pixels nearest that row, per vertical strip
        edges = np.linspace(0, W, self.n_strips + 1)
        centres = (edges[:-1] + edges[1:]) / 2
        near = np.abs(vote[:, None] - peaks[None, :]).argmin(1)
        strip = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, self.n_strips - 1)
        base = np.tile(peaks.astype(np.float32)[:, None], (1, self.n_strips))
        half = np.diff(peaks).min() / 2
        for r in range(len(peaks)):
            for s_ in range(self.n_strips):
                m = (near == r) & (strip == s_) & (np.abs(vote - peaks[r]) < half)
                if m.sum() >= 20:
                    base[r, s_] = np.median(vote[m])
        bx = np.stack([np.interp(np.arange(W), centres, base[r]) for r in range(len(peaks))])  # (R, W)
        # assign every signal pixel (offset known or not) to the nearest row baseline by its vote
        sy, sx = np.nonzero(sig)
        v_all = sy + np.where(np.isfinite(o[sy, sx]), o[sy, sx], 0.0)
        r_all = np.abs(v_all[None, :] - bx[:, sx]).argmin(0)
        lines = []
        for r in range(len(peaks)):
            m = np.zeros((H, W), bool)
            k = r_all == r
            m[sy[k], sx[k]] = True
            if m.sum() == 0:
                continue
            ln = self._line(fm, torch.from_numpy(m))
            ln[ln < 5] = float("nan")
            if (~torch.isnan(ln)).sum() > self.min_line_width:
                lines.append(ln)
        if lines:  # drop fragment 'rows' (stray header marks / text) that a real lead row never is: < 25 % of the widest row
            cov = [int((~torch.isnan(ln)).sum()) for ln in lines]
            lines = [ln for ln, c in zip(lines, cov) if c >= self.min_row_cov * max(cov)]
        if not lines:
            self.fallback = "no rows decoded"
            return SignalExtractor.__call__(self, fmap)
        self.num_peaks = len(lines)
        return torch.stack(lines, 0)


class DecoupledGatedExtractor(SignalExtractor):
    """N3b (2026-11-04): the gated tip rule with two fixes found on the 323-image run (worst: D0_004229_04 -3.4 dB).

    1. Decoupled structure. GatedExtremumExtractor returned the moved y values to Open-ECG's structural steps too:
       good/rejected region classification, end-point matching and merging of line pieces. On some pages that
       changed which pieces form which row (D0_004229_04: III, aVF, V3 emptied, V1 took 3,659 samples, -9 dB on
       those leads). Here every structural decision uses the plain centroid line, exactly as production; the gated
       values are carried alongside and swapped in at the very end, piece for piece.
    2. Contiguous stroke. The tip is the end of the ink RUN that contains the centroid in that column, not the
       outermost strong pixel of the whole region, so ink of another row, text or a stain in the same column (but
       not touching this trace there) can no longer be taken as the peak (D0_012801_10 II/V2: +1.4 mV spikes).
    Optional (cap_mm > 0, name _cN): the tip may move at most cap_mm from the centroid. Optional (apex, name _a1): move
    only in the column where the stroke reaches furthest within +-w columns (a column on the side of a QRS stroke,
    which spans R to S, is not a peak; D0_012801_10 V3: an S-wave column was moved +1.6 mV)."""

    def __init__(self, w=3, frac=0.5, k_thick=2.0, prom_mm=1.0, base_mm=5.0, cap_mm=0.0, contiguous=True, apex=False,
                 **kw):
        super().__init__(**kw)
        self.w, self.frac, self.k_thick, self.prom_mm, self.base_mm = w, frac, k_thick, prom_mm, base_mm
        self.cap_mm, self.contiguous, self.apex = cap_mm, contiguous, apex
        self.px_per_mm = 8.0

    def _gate(self, fmap, mask, line):
        import numpy as np
        from scipy.ndimage import median_filter
        masked = torch.where(mask, fmap, torch.zeros_like(fmap))
        cmax = masked.max(0).values
        strong_t = (masked >= (self.frac * cmax).unsqueeze(0).clamp(min=1e-6)) & (masked > 0)
        H = fmap.shape[0]
        pos = torch.arange(H, dtype=torch.float32).view(-1, 1).expand_as(masked)
        t = torch.where(strong_t, pos, torch.full_like(pos, float("inf"))).min(0).values.numpy()
        b = torch.where(strong_t, pos, torch.full_like(pos, -float("inf"))).max(0).values.numpy()
        extent = b - t
        ln = line.numpy().astype(np.float64)
        fin = np.isfinite(ln) & np.isfinite(extent)
        if fin.sum() < 20:
            return line.clone()
        thick = max(1.0, float(np.median(extent[fin])) + 1.0)
        r = max(3, int(round(self.base_mm * self.px_per_mm)))
        base = median_filter(np.where(np.isfinite(ln), ln, np.nanmedian(ln)), size=2 * r + 1, mode="nearest")
        k = 2 * self.w + 1
        hi = torch.where(torch.isfinite(line), line, torch.full_like(line, float("inf")))
        lo = torch.where(torch.isfinite(line), line, torch.full_like(line, -float("inf")))
        win_min = (-F.max_pool1d((-hi).view(1, 1, -1), k, 1, self.w).view(-1)).numpy()
        win_max = F.max_pool1d(lo.view(1, 1, -1), k, 1, self.w).view(-1).numpy()
        prom = np.abs(ln - base) > self.prom_mm * self.px_per_mm
        cand_p = fin & prom & (ln <= win_min + 1e-6) & (ln < base)
        cand_t = fin & prom & (ln >= win_max - 1e-6) & (ln > base) & ~cand_p
        out = ln.copy()
        if not (cand_p.any() or cand_t.any()):
            return line.clone()
        strong = strong_t.numpy()
        cap = self.cap_mm * self.px_per_mm if self.cap_mm > 0 else np.inf
        for x in np.where(cand_p | cand_t)[0]:
            col = strong[:, x]
            if self.contiguous:                                         # ink run that contains (or is nearest to) the centroid
                ys = np.where(col)[0]
                y0 = int(ys[np.argmin(np.abs(ys - ln[x]))])
                top = y0
                while top > 0 and col[top - 1]:
                    top -= 1
                bot = y0
                while bot < H - 1 and col[bot + 1]:
                    bot += 1
            else:
                top, bot = t[x], b[x]
            if bot - top + 1.0 <= self.k_thick * thick:                 # gate 1: tall stroke (on the run itself)
                continue
            if self.apex:                                               # gate 3: this column holds the stroke's apex, i.e.
                nb = np.r_[max(0, x - self.w):x, x + 1:min(len(ln), x + self.w + 1)]   # no neighbour column reaches further
                if cand_p[x] and np.any(t[nb] < top - 1):               # (else it is the side of a QRS stroke, not the tip)
                    continue
                if cand_t[x] and np.any(b[nb] > bot + 1):
                    continue
            if cand_p[x]:
                out[x] = max(ln[x] - cap, min(ln[x], top + thick / 2))
            else:
                out[x] = min(ln[x] + cap, max(ln[x], bot - thick / 2))
        return torch.tensor(out, dtype=line.dtype)

    def _extract_candidate_lines(self, fmap):
        import numpy as np
        from skimage.measure import label
        lab = self._label_regions(fmap)
        zero_mask = lab == 0
        big_offset = lab.max() + 1000
        for i in range(self.split_num_stripes):
            sl = slice(i * lab.shape[1] // self.split_num_stripes, (i + 1) * lab.shape[1] // self.split_num_stripes)
            lab[:, sl] += big_offset * i + label(lab[:, sl] > 0, connectivity=1)
        lab[zero_mask] = 0
        good, gated, rejected, rej_maps = [], [], [], []
        for lid in np.unique(lab):
            if lid == 0:
                continue
            mask = torch.tensor(lab == lid)
            line = SignalExtractor._extract_line_from_region(self, fmap, mask)    # centroid: structure as production
            if self._classify_line(line, mask):
                good.append(line); gated.append(self._gate(fmap, mask, line))
            else:
                rejected.append(line); rej_maps.append(fmap * mask)
        for line in (*good, *rejected):
            line[line < 5] = float("nan")
        for g, line in zip(gated, good):
            g[torch.isnan(line)] = float("nan")
        self._good_gated = gated
        return good, rejected, rej_maps

    def __call__(self, feature_map):
        fmap = feature_map.cpu().clone()
        good = self._iterative_extraction(fmap)
        gated = self._good_gated
        keep = [i for i, ln in enumerate(good) if (~torch.isnan(ln)).sum() > self.min_line_width]
        if not keep:
            return torch.empty((0, feature_map.shape[1]), dtype=torch.float32)
        lines = torch.stack([good[i] for i in keep]); glines = torch.stack([gated[i] for i in keep])
        lines = lines.clone(); lines[lines == 0] = float("nan"); glines[torch.isnan(lines)] = float("nan")
        valid = lines.nan_to_num(0.0).abs().sum(0) > 0
        first, last = torch.nonzero(valid, as_tuple=True)[0][[0, -1]].tolist()
        lines, glines = lines[:, first:last + 1], glines[:, first:last + 1]
        min_c, max_c, heights, W = self.extract_graph_params(lines)
        cost, wrapped = self.compute_cost_matrix(min_c, max_c, W, heights)
        ri, ci = self.match_lines(cost)
        ok = ~wrapped[ri, ci]
        comps = self.get_connected_components(self.build_match_graph(ri[ok], ci[ok]))
        merged, _ = self.merge_components(lines, comps)
        gmerged, _ = self.merge_components(glines, comps)
        out = [(m, g) for m, g in zip(merged, gmerged) if torch.sum(~torch.isnan(m)) >= W // 5]
        if not out:
            return torch.empty((0, feature_map.shape[1]), dtype=torch.float32)
        self.last_centroid = torch.stack([m for m, _ in out])       # for row ordering downstream (merge_rows_like)
        return torch.stack([g for _, g in out])


class CrossingTipExtractor(SignalExtractor):
    """N3b step 2 (2026-11-04): restore QRS tips after production line extraction, on the UNCUT probability map.

    Pixel check on D0_003603_04 (scan; true V4 R 3.01 / S -1.20 mV, V5 R 3.00 mV) showed two mechanisms:
      a. Open-ECG cuts the merged V4/V5 region with its greedy path (507-521 px), so V4's S wave and V5's R apex
         become one fragment (centroid ~470 px). That fragment and V4's main piece overlap in 6 columns, and
         merge_components keeps the FIRST piece's value there -> V4's whole R (213 px, ~2.4 mV) is overwritten.
      b. V5's main piece only reaches 538 px (true apex ~440 px), because its apex went to that fragment.
    Fix, keeping every structural decision of production (pieces, matching, row order):
      h1   overlap hand-over: where two pieces of one row overlap partially, the earlier piece keeps the first half
           of the overlap and the later one the second half (R then S), instead of 'first piece wins';
           a piece fully inside another one never overrides it.
      tip  per row and per prominent local extremum of the centroid line: follow the ink run in the ORIGINAL map
           (before the cut) that contains the line; if it is tall (> k x pen thickness), it is the stroke's apex
           within +-w columns, and the run does not also contain another row's line in that column (shared ink:
           then we cannot tell whose it is and keep the centroid), move to run end -/+ thickness/2.
    px_per_mm is set per image by the harness."""

    def __init__(self, w=3, k_thick=2.0, prom_mm=1.0, base_mm=5.0, handover=True, tips=True, thr=0.1, rescue=True,
                 tol_mm=2.0, **kw):
        super().__init__(**kw)
        self.w, self.k_thick, self.prom_mm, self.base_mm = w, k_thick, prom_mm, base_mm
        self.handover, self.tips, self.thr, self.rescue, self.tol_mm = handover, tips, thr, rescue, tol_mm
        self.px_per_mm = 8.0

    def _rescue(self, rows, shorts, P=None, x_off=0):
        """Put back short pieces (<= min_line_width columns) that production drops. On D0_003603_04 the greedy cut
        leaves each V4 R stroke as its own 9-27 column piece, so all three V4 R waves vanish. A short piece joins
        the row whose band it lies in (median y nearest to the row's median) if one of its ends continues the row
        within tol_mm; it fills the row's empty columns, and in shared columns it wins only where it lies further
        from the row's local baseline (keeps the peak, not the fragment next to it)."""
        import numpy as np
        from scipy.ndimage import median_filter
        R = rows.numpy().astype(np.float64).copy()
        n, W = R.shape
        med = np.array([np.nanmedian(r) for r in R])
        rr = max(3, int(round(self.base_mm * self.px_per_mm)))
        base = np.vstack([median_filter(np.where(np.isfinite(r), r, m), size=2 * rr + 1, mode="nearest")
                          for r, m in zip(R, med)])
        tol = self.tol_mm * self.px_per_mm
        for pc in shorts:
            pc = pc.numpy().astype(np.float64)
            fin = np.isfinite(pc)
            if fin.sum() < 3:
                continue
            xs = np.where(fin)[0]
            r = int(np.argmin(np.abs(med - np.nanmedian(pc))))

            def near(x0, step):
                for k in range(1, 4):
                    x = x0 + step * k
                    if 0 <= x < W and np.isfinite(R[r, x]):
                        return R[r, x]
                return np.nan
            ends = [(pc[xs[0]], near(xs[0], -1)), (pc[xs[-1]], near(xs[-1], 1))]
            ok = any(np.isfinite(b) and abs(a - b) <= tol for a, b in ends)
            if not ok and P is not None:
                # or: in the ORIGINAL (uncut) map, the ink run under the piece also holds the row's line in that
                # column or a neighbour (the piece is a stroke cut off this row, e.g. an R tip)
                for x in xs:
                    run = self._run(P[:, x + x_off], pc[x])
                    if run and any(0 <= x + k < W and np.isfinite(R[r, x + k]) and run[0] - 1 <= R[r, x + k] <= run[1] + 1
                                   for k in (-1, 0, 1)):
                        ok = True
                        break
            if not ok:
                continue
            for x in xs:
                if not np.isfinite(R[r, x]) or abs(pc[x] - base[r, x]) > abs(R[r, x] - base[r, x]):
                    R[r, x] = pc[x]
        return torch.tensor(R, dtype=rows.dtype)

    @staticmethod
    def _handover_merge(lines, components):
        out = []
        for group in components:
            gl = lines[torch.tensor(group)]
            fin = ~torch.isnan(gl)
            span = []
            for r in range(gl.shape[0]):
                c = torch.where(fin[r])[0]
                span.append((int(c[0]), int(c[-1])) if len(c) else (10 ** 9, -1))
            merged = torch.full((gl.shape[1],), float("nan"))
            cnt = fin.sum(0)
            for col in torch.where(cnt > 0)[0].tolist():
                cand = torch.where(fin[:, col])[0].tolist()
                pick = cand[0]                                           # production rule ('first valid')
                if len(cand) == 2:
                    a, b = sorted(cand, key=lambda r: span[r][0])
                    (sa, ea), (sb, eb) = span[a], span[b]
                    if sa <= sb and ea >= eb:
                        pick = a                                         # b lies inside a
                    elif sb <= sa and eb >= ea:
                        pick = b
                    else:
                        pick = a if col <= (sb + ea) / 2 else b          # partial overlap: hand over at the middle
                merged[col] = gl[pick, col]
            out.append(merged)
        return out

    def _run(self, col, y):
        import numpy as np
        on = col > self.thr
        ys = np.where(on)[0]
        if not len(ys):
            return None
        y0 = int(ys[np.argmin(np.abs(ys - y))])
        if abs(y0 - y) > 3:
            return None
        top = bot = y0
        while top > 0 and on[top - 1]:
            top -= 1
        while bot < len(on) - 1 and on[bot + 1]:
            bot += 1
        return top, bot

    def _shared(self, P, L, r, x, x_off, top, bot, thick):
        """True if the ink run [top, bot] in column x, or a run in column x-1 / x+1 that touches it, also holds
        another row's line (photo D0_003603_06: V5's apex run was V4's S downstroke, whose line value sits in the
        next column; without the neighbour check V5 R read 4.4 mV, true 3.0)."""
        import numpy as np
        W = L.shape[1]
        spans = [(x, top - thick, bot + thick)]
        for dx in (-1, 1):
            c = x + dx
            if not 0 <= c < W:
                continue
            on = P[:, c + x_off] > self.thr
            ys = np.where(on[int(max(0, top - 1)): int(min(len(on), bot + 2))])[0]
            if len(ys):                                                  # grow the touching run in column c
                a = b = int(ys[0] + max(0, top - 1))
                while a > 0 and on[a - 1]:
                    a -= 1
                while b < len(on) - 1 and on[b + 1]:
                    b += 1
                spans.append((c, a - 1, b + 1))
        for c, a, b in spans:
            o = np.delete(L[:, c], r)
            o = o[np.isfinite(o)]
            if np.any((o >= a) & (o <= b)):
                return True
        return False

    def _tips(self, lines, P, x_off):
        import numpy as np
        from scipy.ndimage import median_filter
        L = lines.numpy().astype(np.float64)
        out = L.copy()
        n, W = L.shape
        for r in range(n):
            ln = L[r]
            fin = np.isfinite(ln)
            if fin.sum() < 50:
                continue
            xs = np.where(fin)[0]
            ext = np.full(W, np.nan); tops = np.full(W, np.nan); bots = np.full(W, np.nan)
            shared = np.zeros(W, bool)
            for x in xs:
                rb = self._run(P[:, x + x_off], ln[x])
                if rb:
                    tops[x], bots[x] = rb; ext[x] = rb[1] - rb[0]
                    o = np.delete(L[:, x], r)
                    shared[x] = bool(np.any((o >= rb[0]) & (o <= rb[1])))
            if np.isfinite(ext).sum() < 50:
                continue
            thick = max(1.0, float(np.nanmedian(ext)) + 1.0)
            rr = max(3, int(round(self.base_mm * self.px_per_mm)))
            base = median_filter(np.where(fin, ln, np.nanmedian(ln)), size=2 * rr + 1, mode="nearest")
            for x in xs:
                if not np.isfinite(ext[x]) or ext[x] + 1 <= self.k_thick * thick:
                    continue
                if abs(ln[x] - base[x]) <= self.prom_mm * self.px_per_mm:
                    continue
                lo, hi = max(0, x - self.w), min(W, x + self.w + 1)
                nb = np.r_[lo:x, x + 1:hi]
                nb = nb[~shared[nb]]                                     # a neighbour run holding another row is no reference
                up = ln[x] < base[x]
                if up:
                    if not (ln[x] <= np.nanmin(ln[lo:hi]) + 1e-6) or np.any(tops[nb] < tops[x] - 1):
                        continue
                else:
                    if not (ln[x] >= np.nanmax(ln[lo:hi]) - 1e-6) or np.any(bots[nb] > bots[x] + 1):
                        continue
                if self._shared(P, L, r, x, x_off, tops[x], bots[x], thick):
                    continue                                             # shared ink with another row
                out[r, x] = min(ln[x], tops[x] + thick / 2) if up else max(ln[x], bots[x] - thick / 2)
        return torch.tensor(out, dtype=lines.dtype)

    def __call__(self, feature_map):
        P = feature_map.cpu().numpy().astype("float32")
        fmap = feature_map.cpu().clone()
        allp = self._iterative_extraction(fmap)
        good = [ln for ln in allp if (~torch.isnan(ln)).sum() > self.min_line_width]
        shorts = [ln for ln in allp if 0 < (~torch.isnan(ln)).sum() <= self.min_line_width]
        if not good:
            return torch.empty((0, feature_map.shape[1]), dtype=torch.float32)
        lines = torch.stack(good).clone()
        lines[lines == 0] = float("nan")
        valid = lines.nan_to_num(0.0).abs().sum(0) > 0
        first, last = torch.nonzero(valid, as_tuple=True)[0][[0, -1]].tolist()
        lines = lines[:, first:last + 1]
        self._first = first
        min_c, max_c, heights, W = self.extract_graph_params(lines)
        cost, wrapped = self.compute_cost_matrix(min_c, max_c, W, heights)
        ri, ci = self.match_lines(cost)
        ok = ~wrapped[ri, ci]
        comps = self.get_connected_components(self.build_match_graph(ri[ok], ci[ok]))
        prod, _ = self.merge_components(lines, comps)
        new = self._handover_merge(lines, comps) if self.handover else prod
        keep = [i for i, m in enumerate(prod) if torch.sum(~torch.isnan(m)) >= W // 5]
        if not keep:
            return torch.empty((0, feature_map.shape[1]), dtype=torch.float32)
        self.last_centroid = torch.stack([prod[i] for i in keep])       # production lines: row order downstream
        out = torch.stack([new[i] for i in keep])
        if self.rescue and shorts:
            sh = [p.clone()[first:last + 1] for p in shorts]
            for p in sh:
                p[p == 0] = float("nan")
            out = self._rescue(out, sh, P, first)
        if self.tips:
            out = self._tips(out, P, first)
        return out


def merge_rows_like(lines, centroid):
    """LeadIdentifier._merge_nonoverlapping_lines, but the row ORDER comes from the centroid lines.

    Open-ECG sorts rows by their mean y before merging non-overlapping pieces. Two pieces of one printed row can have
    near-identical means (D0_004229_04: 983.83 vs 983.90 px), so moving a few peak tips by a few px swapped them and
    re-assigned whole leads (-9 dB). With the order fixed by the centroid (= production), only y values change."""
    if lines.shape[0] > 1:
        order = torch.argsort(torch.nanmean(centroid, dim=1))
        lines = lines[order]
    changed = True
    while changed and lines.shape[0] > 1:
        changed, new, i = False, [], 0
        while i < lines.shape[0]:
            if i < lines.shape[0] - 1:
                r1, r2 = lines[i], lines[i + 1]
                if not torch.any(~(torch.isnan(r1) | torch.isnan(r2))):
                    new.append(torch.where(torch.isnan(r1), r2, r1)); i += 2; changed = True
                    continue
            new.append(lines[i]); i += 1
        lines = torch.stack(new)
    return lines


def make(variant):
    if variant == "m1":
        return M1Extractor()
    if variant == "m1_ext":
        return M1Extractor(extremum=True)
    if variant in ("baseline", "colmean"):                                # colmean = baseline, re-run to save all signals
        return SignalExtractor()
    if variant.startswith("tipx") or variant in ("handover", "rescue"):              # N3b step 2: tipx_k2_p1_w3[_h0]
        if variant == "handover":
            return CrossingTipExtractor(tips=False, rescue=False)
        if variant == "rescue":
            return CrossingTipExtractor(tips=False)
        p = dict(x[:1] and (x[0], x[1:]) for x in variant.split("_")[1:])
        return CrossingTipExtractor(w=int(p.get("w", 3)), k_thick=float(p.get("k", 2)), prom_mm=float(p.get("p", 1)),
                                    handover=p.get("h", "1") != "0", thr=float(p.get("t", 0.1)),
                                    rescue=p.get("r", "1") != "0", tol_mm=float(p.get("o", 2)))
    if variant.startswith("gatedc") or variant.startswith("gatedd"):       # N3b: gatedc_* contiguous run, gatedd_* decoupled only
        p = dict(x[:1] and (x[0], x[1:]) for x in variant.split("_")[1:])
        return DecoupledGatedExtractor(w=int(p.get("w", 3)), k_thick=float(p.get("k", 2)), prom_mm=float(p.get("p", 1)),
                                       frac=float(p.get("f", 0.5)), cap_mm=float(p.get("c", 0)),
                                       contiguous=variant.startswith("gatedc"), apex="a1" in variant.split("_"))
    if variant.startswith("gated"):                                       # e.g. gated_k2_p1_w3
        p = dict(x[:1] and (x[0], x[1:]) for x in variant.split("_")[1:])
        return GatedExtremumExtractor(w=int(p.get("w", 3)), k_thick=float(p.get("k", 2)), prom_mm=float(p.get("p", 1)),
                                      frac=float(p.get("f", 0.5)))
    if variant == "extremum":
        return ExtremumExtractor()
    if variant.startswith("extremum_"):                                   # e.g. extremum_w2_e2_f0.3
        p = dict(x[:1] and (x[0], x[1:]) for x in variant.split("_")[1:])
        return ExtremumExtractor(w=int(p.get("w", 3)), min_extent=float(p.get("e", 3)), frac=float(p.get("f", 0.5)))
    raise ValueError(variant)
