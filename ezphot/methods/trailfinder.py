"""Satellite-trail finder for single frames (numpy/scipy/cv2/numba/bottleneck; no ezphot import).

Origin: the Radon-transform method of acstools findsat_mrt (Stark et al. 2022: a linear feature is a point in Radon
space), reimplemented for 7DT single frames (9576 x 6388 CMOS, 0.5"/px) and for speed. Tested only on 7DT 1x1 100 s
single frames (on stacks only one DIA coadd): 65 frames to set the thresholds (13 trails found on 11 frames),
68 independent frames (14 on 13), 40 frames without trails (none found), 96 frames of an outside test with satellite
trains and parallel trails (43 on 29), and injected trails (8 frames x 225); all lengths in DEFAULTS are native
pixels of those frames.
Changes from findsat_mrt:
  1. Detection on a heavily binned image (default 16 x 16 block mean, 0.24 Mpx) after a local background and
     row/column destriping; the image is expressed in units of the local noise.
  2. Clipped-sum Radon transform instead of the median Radon transform: source blobs (bright stars) are masked from a
     connected-component pass and the remaining pixels are clipped at +-zclip, then summed along every line with one
     numba pass per angle (nearest-neighbour rho binning, no image rotation). The median-Radon response to a trail
     covering less than half of the path (partial trails: GEO satellites, shutter-cut trails) stays at the noise level
     whatever the trail brightness (15 % coverage -> 0.22 sigma); the clipped sum grows with the covered fraction.
  3. Bright short trails are also taken directly from thin elongated connected components.
  4. Every candidate is measured on the native-resolution image in a strip along the line: angle/offset refinement
     (shear search), along-trail extent, cross-trail width. Only the measured extent is masked.
  5. An accepted trail goes into the mask at once and later candidates are measured without its pixels; the strip of
     an accepted trail is then measured again (up to max_neighbours times), so parallel trails within the search
     half-width (72 px: satellite trains, GEO clusters) and further stretches of the same line are found. Around an
     accepted trail the Radon map is suppressed only over its search strip.
  6. The extent of a bright trail is taken with the row threshold raised to 20 % of the trail level, then extended
     over the rows that stay above the noise threshold (row_snr) without a gap, so that a trail whose brightness
     changes strongly along the line is masked over its whole length.
  7. Faint partial trails: the Radon peaks left after the main pass (threshold radon_thresh 6.5), down to
     faint_radon_thresh (3.5), are kept when a stretch of the line (1504-6000 px) stands out against the rest of the
     line (faint_win_thresh) and against the same stretch of the 20 parallel lines next to it (faint_ridge_thresh);
     at most faint_max_candidates (2) are measured, on that stretch first, and accepted only with length >= 1500 px
     and persistence >= 0.75. These limits also apply to the parallel trails of 5. A trail that reaches an end of the
     stretch is measured again along the whole line; when that fails it is kept as measured on the stretch, so it is
     masked over that stretch only (faint_check_max_px, at most about 3600 px).
  8. The noise of the summed profile is taken from cells with data only (cells outside the image, in source blobs or
     in accepted bands no longer lower it); a line lying inside the ignored image border (edge_px) is rejected.
Injected trails: single trails recovered 546 of 1176 (peak 0.3 sigma of the pixel noise, 2000 px: 14/24; 0.5 sigma,
1500 px: 15/24), both trails of a parallel pair 25-200 px apart 460/480, the faint half of a trail whose halves differ
5-20x in brightness masked over more than 90 % in 116/144; extra detections in 3 of 1656 trials (4 trails) and in 2
more of the 144 trials with a brightness change.
Limits (from the tests above):
  - faint partial trails are found only in part: at peak 0.3 sigma and 2000-3000 px 20-60 % of the injected ones;
    short faint trails (about 1000 px, peak below 1 sigma of the pixel noise) are mostly missed; a trail must be lit
    over more than half of the 200 px running-median window along the line, so flickering trails with a low lit
    fraction are missed (not tested); trails wider than 40 px FWHM are rejected;
  - a faint partial trail may not be masked to its end when its end fades below the row threshold (one test trail:
    measured length 1800 px, +3.4 sigma left in the 800 px before its start);
  - the band can be more than 500 px longer than the trail (80 of the 1176 injected single trails, peak
    0.1-3 sigma; up to 2356 px; only sky is masked in addition);
  - one trail can be returned as two trails (two bands on the same line), even when it is not broken (synthetic
    parallel triple at 1.0 sigma: all three masked in full, the third as bands of 1824 and 4728 px, 4 trails);
  - lines exactly along the rows or columns over the full image (detector row/column pattern included) are removed
    by the destriping and not found, whatever their brightness (synthetic 30 sigma: none; found from 0.1 deg tilt);
  - a parallel trail next to an accepted trail, or a remaining stretch of it, is accepted only with length >= 1500 px
    (faint_min_length_px), so a shorter remaining stretch is not masked however clear it is (synthetic 0.8 sigma pair
    25 px apart: 21 % of the second trail left, 1424 px at snr 40.7 rejected as 'short');
  - a trail at a shallow angle within 72 px (search_halfwidth) of a bright edge row or column can be rejected as
    'edge', its measurement locking onto the bright line (synthetic bright rows 0-2: 0.6 deg missed, 1.5 deg found);
  - other straight features (diffraction spikes, bleeding) are masked as trails as well;
  - the Radon path searches only lines of at least min_path_px (1500 px) through the image, so an image whose
    diagonal is shorter is searched only for bright thin components; cv2.error is raised when the binned diagonal
    hypot(nx // 16, ny // 16) is 25 or less (native diagonal below about 410 px, e.g. 200 x 300, 280 x 280) or a side
    is below 16 px (290 x 290, 300 x 300, 350 x 500 run); twilight frames, other telescopes, binnings and exposures
    were not tested. The outside test has 32 frames with sky 30-343 e-/px (343 near full moon) and 32 with
    12-30 e-/px, and its review (of an earlier development version of this module) reported no false bands. After
    integration the module was also run on real frames (23 with trails and 8 without, compared with ezphot 0.16.0; on
    42 frames the results equal those of the stand-alone prototype); on stacks only one DIA coadd was searched (no
    trail found).
The numba kernels use cache=True; numba sets up the cache when this module is imported, in NUMBA_CACHE_DIR if set,
else __pycache__ next to this file, else the user cache directory (e.g. ~/.cache/numba). MaskGenerator imports this
module only when it searches for trails, so with no writable cache location the search is skipped with a warning.
The first call in a process also reads the kernels from the numba cache or compiles them. Per 7DT frame (stand-alone
prototype, one thread, after the first call, minimum of 3 calls per frame): median 0.128 s on 40 frames without trails
(0.112-0.182 s), 0.242 s on 23 frames with trails (0.167-0.530 s; 0.53 s for a satellite train). In ezphot with
8 processes at the same time (otherwise the same): median 0.218 s on 8 frames without trails (0.182-0.356 s), 0.344 s
on 34 frames with trails (0.234-0.609 s). n_threads applies only to the Radon transform; the OpenCV calls (cv2.resize,
cv2.dilate, cv2.fillPoly) follow OpenCV's own thread setting, which this module does not change (cv2.getNumThreads()
= 128 per worker, measured on the test server).

find_trails(image) -> (mask or None, trails, info)
"""
import time
from concurrent.futures import ThreadPoolExecutor

import bottleneck as bn
import cv2
import numpy as np
from numba import njit
from scipy import ndimage as ndi

_MAD = 1.4826


# ----------------------------------------------------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True, nogil=True)
def _radon(z, wf, cos, sin, nrho):
    """Sum of z and of wf along lines. S[k, i], N[k, i]: angle k (normal direction), rho bin i (1 px)."""
    ny, nx = z.shape
    nth = cos.size
    S = np.zeros((nth, nrho), np.float32)
    N = np.zeros((nth, nrho), np.float32)
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    r0 = 0.5 * (nrho - 1) + 0.5
    for k in range(nth):
        c = cos[k]
        s = sin[k]
        Sk = S[k]
        Nk = N[k]
        for y in range(ny):
            r = (y - cy) * s - cx * c + r0
            zr = z[y]
            wr = wf[y]
            for x in range(nx):
                i = int(r)
                Sk[i] += zr[x]
                Nk[i] += wr[x]
                r += c
    return S, N


@njit(cache=True, fastmath=True, nogil=True)
def _radon_points(xs, ys, vals, wts, cx, cy, cos, sin, S, N, sign):
    """Add (sign=+1) or remove (sign=-1) a list of pixels from the Radon sums."""
    nrho = S.shape[1]
    r0 = 0.5 * (nrho - 1) + 0.5
    for k in range(cos.size):
        c = cos[k]
        s = sin[k]
        for j in range(xs.size):
            i = int((xs[j] - cx) * c + (ys[j] - cy) * s + r0)
            S[k, i] += sign * vals[j]
            N[k, i] += sign * wts[j]


@njit(cache=True, nogil=True)
def _label_stats(lab, n):
    """Area, bounding box and first/second moments of every label."""
    ny, nx = lab.shape
    area = np.zeros(n + 1, np.int64)
    x0 = np.full(n + 1, nx, np.int64)
    x1 = np.full(n + 1, -1, np.int64)
    y0 = np.full(n + 1, ny, np.int64)
    y1 = np.full(n + 1, -1, np.int64)
    mom = np.zeros((n + 1, 5), np.float64)      # sx, sy, sxx, syy, sxy
    for y in range(ny):
        for x in range(nx):
            l = lab[y, x]
            if l:
                area[l] += 1
                if x < x0[l]:
                    x0[l] = x
                if x > x1[l]:
                    x1[l] = x
                if y < y0[l]:
                    y0[l] = y
                if y > y1[l]:
                    y1[l] = y
                mom[l, 0] += x
                mom[l, 1] += y
                mom[l, 2] += x * x
                mom[l, 3] += y * y
                mom[l, 4] += x * y
    return area, x0, x1, y0, y1, mom


@njit(cache=True, fastmath=True, nogil=True)
def _strip(img, bad, B, skip, px, py, dx, dy, nxn, nyn, nt, step, U):
    """Strip along a line at native resolution.

    P[i, j] = mean of img over `step` consecutive 1-px samples along the line, at across-offset j - U (px),
    nearest-neighbour. (px, py): start point; (dx, dy): unit direction; (nxn, nyn): unit normal. NaN where no data.
    bad: boolean image binned by B (source blobs); those pixels are skipped.
    skip: uint8 image at native resolution (bands of the trails accepted so far); those pixels are skipped.
    """
    ny, nx = img.shape
    nyb, nxb = bad.shape
    nu = 2 * U + 1
    P = np.full((nt, nu), np.nan, np.float32)
    for i in range(nt):
        for j in range(nu):
            u = j - U
            acc = 0.0
            cnt = 0
            bx = px + u * nxn + (i * step) * dx
            by = py + u * nyn + (i * step) * dy
            for k in range(step):
                xi = int(bx + k * dx + 0.5)
                yi = int(by + k * dy + 0.5)
                if xi >= 0 and xi < nx and yi >= 0 and yi < ny:
                    xb = xi // B
                    yb = yi // B
                    if xb < nxb and yb < nyb and bad[yb, xb]:
                        continue
                    if skip[yi, xi]:
                        continue
                    v = img[yi, xi]
                    if v == v:
                        acc += v
                        cnt += 1
            if cnt * 2 >= step:
                P[i, j] = acc / cnt
    return P


@njit(cache=True, fastmath=True, nogil=True)
def _shear_search(Z, W, tan_d, tmid):
    """Clipped-sum profile for every small rotation: A[d, j] = sum_i Z[i, j + (i - tmid) * tan_d[d]] / sqrt(count)."""
    nt, nu = Z.shape
    nd = tan_d.size
    Q = np.zeros((nd, nu), np.float32)
    for d in range(nd):
        td = tan_d[d]
        acc = np.zeros(nu, np.float32)
        cnt = np.zeros(nu, np.float32)
        for i in range(nt):
            sh = (i - tmid) * td
            ish = int(np.floor(sh + 0.5))
            j0 = max(0, -ish)
            j1 = min(nu, nu - ish)
            for j in range(j0, j1):
                acc[j] += Z[i, j + ish]
                cnt[j] += W[i, j + ish]
        for j in range(nu):
            if cnt[j] > 0:
                Q[d, j] = acc[j] / np.sqrt(cnt[j])
    return Q


@njit(cache=True, fastmath=True, nogil=True)
def _run_offsets(z, wf, c, s, rho, j0, L, offs):
    """Sum / sqrt(count) of the run [j0, j0 + L) (binned px along the line from its middle) on the line itself and
    on parallel lines: one value per offset in `offs` (binned px, each 3 px wide); NaN with less than half the data."""
    ny, nx = z.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    out = np.full(offs.size, np.nan, np.float64)
    for q in range(offs.size):
        a = 0.0
        b = 0.0
        for j in range(j0, j0 + L):
            for d in range(-1, 2):
                r = rho + offs[q] + d
                xi = int(np.floor(cx + r * c - j * s + 0.5))
                yi = int(np.floor(cy + r * s + j * c + 0.5))
                if xi >= 0 and xi < nx and yi >= 0 and yi < ny:
                    a += z[yi, xi]
                    b += wf[yi, xi]
        if b >= 1.5 * L:
            out[q] = a / np.sqrt(b)
    return out


@njit(cache=True, fastmath=True, nogil=True)
def _line_runs(z, wf, c, s, rho, runs, stride):
    """Most significant partial run along a line of the binned detection image (3 px wide).

    Line: normal (c, s), offset rho (binned px) from the centre. For every run length in `runs` (binned px) and every
    start (step `stride`): (sum inside - mean outside x count) / sqrt(count), i.e. the excess of the run over the
    rest of the same line. Returns (best value, start, length); 0 when no run has enough data inside and outside.
    """
    ny, nx = z.shape
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    nt = int(np.hypot(nx, ny)) + 2
    tmid = nt // 2
    cs = np.zeros(nt + 1, np.float64)
    cn = np.zeros(nt + 1, np.float64)
    for j in range(nt):
        t = j - tmid
        a = 0.0
        b = 0.0
        for d in range(-1, 2):
            xi = int(np.floor(cx + (rho + d) * c - t * s + 0.5))
            yi = int(np.floor(cy + (rho + d) * s + t * c + 0.5))
            if xi >= 0 and xi < nx and yi >= 0 and yi < ny:
                a += z[yi, xi]
                b += wf[yi, xi]
        cs[j + 1] = cs[j] + a
        cn[j + 1] = cn[j] + b
    S = cs[nt]
    N = cn[nt]
    best = 0.0
    bj = 0
    bl = 0
    for r in range(runs.size):
        L = runs[r]
        for j in range(0, nt - L + 1, stride):
            nw = cn[j + L] - cn[j]
            if nw < 1.5 * L:                                   # at least half of the run has data
                continue
            no = N - nw
            if no < 0.5 * nw:                                  # a run covering most of the line: the full-line sum
                continue
            sw = cs[j + L] - cs[j]
            v = (sw - nw * (S - sw) / no) / np.sqrt(nw * (1.0 + nw / no))
            if v > best:
                best = v
                bj = j - tmid
                bl = L
    return best, bj, bl


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def _grid_stats(b, m):
    """Block median and MAD sigma on an m x m grid of the (binned) image, 3x3 median smoothed, upsampled."""
    ny, nx = b.shape
    gy, gx = -(-ny // m), -(-nx // m)
    pad = np.full((gy * m, gx * m), np.nan, np.float32)
    pad[:ny, :nx] = b
    cells = pad.reshape(gy, m, gx, m).transpose(0, 2, 1, 3).reshape(gy * gx, m * m)
    nfin = np.isfinite(cells).sum(axis=1)
    med = bn.nanmedian(cells, axis=1)
    sig = _MAD * bn.nanmedian(np.abs(cells - med[:, None]), axis=1)
    bad = (nfin < 0.25 * m * m) | ~np.isfinite(med) | ~np.isfinite(sig)
    gmed = bn.nanmedian(med[~bad]) if (~bad).any() else 0.0
    gsig = bn.nanmedian(sig[~bad]) if (~bad).any() else 1.0
    med[bad] = gmed
    sig[bad] = gsig
    med = ndi.median_filter(med.reshape(gy, gx), size=3, mode='nearest')
    sig = ndi.median_filter(sig.reshape(gy, gx), size=3, mode='nearest')
    sig = np.maximum(sig, 0.25 * gsig if gsig > 0 else 1e-6)
    bg = cv2.resize(med.astype(np.float32), (gx * m, gy * m), interpolation=cv2.INTER_CUBIC)[:ny, :nx]
    sg = cv2.resize(sig.astype(np.float32), (gx * m, gy * m), interpolation=cv2.INTER_LINEAR)[:ny, :nx]
    return bg, sg


def _clip_line(theta, rho, cx, cy, nx, ny):
    """Segment of the line (normal angle theta [rad], offset rho from the centre) inside the image: t range."""
    c, s = np.cos(theta), np.sin(theta)
    p0 = np.array([cx + rho * c, cy + rho * s])
    d = np.array([-s, c])
    tmin, tmax = -np.inf, np.inf
    for p, dd, lim in ((p0[0], d[0], nx - 1.0), (p0[1], d[1], ny - 1.0)):
        if abs(dd) < 1e-12:
            if p < 0 or p > lim:
                return None
            continue
        ta, tb = (0.0 - p) / dd, (lim - p) / dd
        if ta > tb:
            ta, tb = tb, ta
        tmin, tmax = max(tmin, ta), min(tmax, tb)
    if not np.isfinite(tmin) or tmax <= tmin:
        return None
    return p0, d, np.array([c, s]), tmin, tmax


def _runs(flag):
    """Start/stop indices (stop exclusive) of the True runs of a 1-D boolean array."""
    f = np.concatenate(([False], flag, [False]))
    d = np.flatnonzero(f[1:] != f[:-1])
    return d[0::2], d[1::2]


def _znorm(S, N, nmin, blk):
    """Normalised significance map: best of rho widths 1 and 3; baseline = block medians along rho (linear
    interpolation), scale = MAD per angle (never below 1). Also returns the scale of the width-3 sums per angle."""
    nth, nrho = S.shape
    nb = nrho // blk
    best = None
    for wd in (1, 3):
        if wd == 1:
            Sw, Nw = S, N
        else:
            Sw = S.copy()
            Nw = N.copy()
            Sw[:, 1:] += S[:, :-1]
            Sw[:, :-1] += S[:, 1:]
            Nw[:, 1:] += N[:, :-1]
            Nw[:, :-1] += N[:, 1:]
        Q = Sw / np.sqrt(np.maximum(Nw, 1.0))
        Q[Nw < nmin * wd] = np.nan
        base = bn.nanmedian(Q[:, :nb * blk].reshape(nth, nb, blk), axis=2)
        base = np.nan_to_num(base).astype(np.float32)
        full = np.empty((nth, nrho), np.float32)
        full[:, :nb * blk] = cv2.resize(base, (nb * blk, nth), interpolation=cv2.INTER_LINEAR)
        full[:, nb * blk:] = full[:, nb * blk - 1:nb * blk]
        Q -= full
        sc = _MAD * bn.nanmedian(np.abs(Q), axis=1)
        sc = np.where(np.isfinite(sc), np.maximum(sc, 1.0), np.inf).astype(np.float32)
        Q /= sc[:, None]
        np.nan_to_num(Q, copy=False, nan=0.0)
        best = Q if best is None else np.maximum(best, Q)
    return best, sc


def _band_pixels(shape, x0, y0, x1, y1, hw):
    """Boolean image: pixels within hw of the segment (x0, y0)-(x1, y1) (same units as the pixel grid)."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    dx, dy = x1 - x0, y1 - y0
    L2 = max(dx * dx + dy * dy, 1e-9)
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0.0, 1.0)
    return np.hypot(xx - (x0 + t * dx), yy - (y0 + t * dy)) <= hw


# ----------------------------------------------------------------------------------------------------------------------
# candidate measurement on the native image
# ----------------------------------------------------------------------------------------------------------------------
def _profile(img, bad, B, skip, theta, rho, par, trange=None):
    """Strip along the line (theta, rho): extent along the line, cross profile, straight-line fit of the centroid."""
    ny, nx = img.shape
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    step = par['step']
    U2 = par['profile_halfwidth']
    seg = _clip_line(theta, rho, cx, cy, nx, ny)
    if seg is None:
        return dict(reason='outside')
    p0, d, n, ta, tb = seg
    if trange is not None:                                       # only a stretch of the line
        ta, tb = max(ta, trange[0]), min(tb, trange[1])
    nt = max(0, int((tb - ta) // step))
    wmed = max(3, int(round(par['median_px'] / step)) | 1)
    if nt < 2 * wmed:
        return dict(reason='short_line')
    ps = p0 + ta * d
    P = _strip(img, bad, B, skip, ps[0], ps[1], d[0], d[1], n[0], n[1], nt, step, U2)
    uu = np.arange(-U2, U2 + 1)
    side = np.abs(uu) > U2 // 2
    R = P - bn.nanmedian(P[:, side], axis=1)[:, None]
    sig = _MAD * bn.nanmedian(np.abs(R[:, side]))
    if not np.isfinite(sig) or sig <= 0:
        return dict(reason='no_noise')
    hwm = wmed // 2

    def runmed(x):                                               # centred running median along the line
        padded = np.concatenate([np.repeat(x[:1], hwm, axis=0), x, np.repeat(x[-1:], hwm, axis=0)])
        return bn.move_median(padded, wmed, axis=0)[wmed - 1:]

    # noise of every row from its side columns (the noise can change along the line: vignetted or dead regions)
    srow = _MAD * bn.nanmedian(np.abs(R[:, side]), axis=1)
    srow = runmed(np.where(np.isfinite(srow) & (srow > 0), srow, sig))
    srow = np.maximum(srow, 0.2 * sig)
    R0 = (np.where(np.isfinite(R), R, 0.0) / srow[:, None]).astype(np.float64)      # strip in units of the row noise
    Rm = runmed(R0)                                              # stars are short along the line, a trail is not

    # centre, summed profile along the line, empirical noise of the sum from the side columns
    h = par['sum_halfwidth']
    cs = np.cumsum(np.concatenate([np.zeros((nt, 1)), Rm], axis=1), axis=1)
    A = cs[:, 2 * h + 1:] - cs[:, :-(2 * h + 1)]                # A[:, j]: sum over columns j .. j + 2h
    ucen = uu[h:len(uu) - h]
    cen = U2 + int(np.argmax(Rm.mean(axis=0)[U2 - 6:U2 + 7])) - 6
    a = A[:, cen - h]
    # their noise from the side columns, cells with data only (R0 is zero where there is none: outside the image,
    # source blobs, bands of accepted trails)
    fin = np.isfinite(R)
    cf = np.cumsum(np.concatenate([np.zeros((nt, 1)), fin], axis=1), axis=1)
    sel = np.abs(ucen) > U2 // 2 + h
    va = A[:, sel][(cf[:, 2 * h + 1:] - cf[:, :-(2 * h + 1)])[:, sel] == 2 * h + 1]
    vm = Rm[:, side][fin[:, side]]
    if va.size < 100 or vm.size < 100:
        return dict(reason='no_noise')
    sa = _MAD * np.median(np.abs(va))
    sm = _MAD * np.median(np.abs(vm))
    if not (sa > 0 and sm > 0):
        return dict(reason='no_noise')
    snr_row = a / sa

    # ---- extent: the run of rows above the threshold (gaps up to 2 x gap_px bridged, except within gap_px of the
    #      ends of the strip) with the largest summed signal.
    #      For a bright trail the threshold is then raised to a fraction of the trail level, so that it is not
    #      chained to weak features further along the line; all measurements below use that run. Its ends are then
    #      extended over the rows that stay above the noise threshold without a gap (ie0, ie1): a trail whose
    #      brightness changes strongly along the line is masked over its whole length.
    gap = max(1, int(round(par['gap_px'] / step)))
    apos = np.clip(a, 0.0, None)

    def best_run(active):
        closed = ndi.binary_closing(active, structure=np.ones(2 * gap + 1), border_value=0) | active
        starts, stops = _runs(closed)
        # (on a strip shorter than a few gaps the closing can leave a run without any active row)
        runs = [(int(j0), int(j1)) for j0, j1 in zip(starts, stops) if active[j0:j1].any()]
        j0, j1 = runs[int(np.argmax([apos[j0:j1].sum() for j0, j1 in runs]))]
        act = np.flatnonzero(active[j0:j1])
        return j0 + int(act[0]), j0 + int(act[-1]) + 1

    active = snr_row > par['row_snr']
    if not active.any():
        return dict(reason='no_active_row')
    i0, i1 = best_run(active)
    lvl = float(np.percentile(snr_row[i0:i1][active[i0:i1]], 75))
    ie0, ie1 = i0, i1
    if par['row_rel'] * lvl > par['row_snr']:
        above = active
        active = snr_row > par['row_rel'] * lvl
        i0, i1 = best_run(active)
        ie0, ie1 = i0, i1
        while ie0 > 0 and above[ie0 - 1]:
            ie0 -= 1
        while ie1 < nt and above[ie1]:
            ie1 += 1
    length = (ie1 - ie0) * step
    persistence = float(active[i0:i1].mean())
    nind = max(1.0, (i1 - i0) / wmed)                           # independent windows
    tot = float(snr_row[i0:i1].mean() * np.sqrt(nind))

    # ---- cross profile over the extent -> FWHM, mask half-width
    sloc = float(np.median(srow[i0:i1]))                         # cell noise over the extent (ADU)
    prof = Rm[i0:i1].mean(axis=0)                               # in units of the cell noise
    perr = sm / np.sqrt(nind)
    cen = U2 + int(np.argmax(prof[U2 - 6:U2 + 7])) - 6
    peak = float(prof[cen])
    fwhm = np.nan
    if peak > 0:
        half = 0.5 * peak
        jl = cen
        while jl > 0 and prof[jl] > half:
            jl -= 1
        jr = cen
        while jr < 2 * U2 and prof[jr] > half:
            jr += 1
        if prof[jl] <= half and prof[jr] <= half:
            xl = jl + (half - prof[jl]) / max(prof[jl + 1] - prof[jl], 1e-12)
            xr = jr - (half - prof[jr]) / max(prof[jr - 1] - prof[jr], 1e-12)
            fwhm = float(xr - xl)
    # mask out to where the profile falls below wing_floor_sigma x the native pixel noise (or its own error)
    floor = max(par['wing_floor_sigma'] * np.sqrt(step), par['wing_nsig'] * perr)
    jl = cen
    while jl > 0 and prof[jl] > floor:
        jl -= 1
    jr = cen
    while jr < 2 * U2 and prof[jr] > floor:
        jr += 1
    hw = max(cen - jl, jr - cen) + par['pad_width_px']
    if np.isfinite(fwhm):
        hw = max(hw, fwhm)
    hw = float(np.clip(hw, par['min_halfwidth_px'], U2))

    # ---- straight-line fit of the centroid along the extent (residual tilt / offset of the line)
    cw = int(min(max(3, np.ceil(fwhm) if np.isfinite(fwhm) else 6), 12))
    lo, hi = max(0, cen - cw), min(2 * U2 + 1, cen + cw + 1)
    Wt = np.clip(Rm[i0:i1, lo:hi], 0.0, None)
    wsum = Wt.sum(axis=1)
    good = wsum > 3.0 * sm * np.sqrt(hi - lo)
    tilt, shift = 0.0, float(cen - U2)
    if good.sum() >= 4:
        ti = np.arange(i0, i1)[good].astype(float)
        uc = (Wt[good] * uu[lo:hi]).sum(axis=1) / wsum[good]
        tm = ti.mean()
        for _ in range(2):
            cf = np.polyfit(ti - tm, uc, 1, w=np.sqrt(wsum[good]))
            res = uc - np.polyval(cf, ti - tm)
            keep = np.abs(res) <= 3 * max(_MAD * np.median(np.abs(res)), 0.3)
            if keep.all() or keep.sum() < 4:
                break
            ti, uc, tm_old = ti[keep], uc[keep], tm
            good = good.copy()
            good[np.flatnonzero(good)[~keep]] = False
            tm = ti.mean()
        tilt = float(cf[0] / step)                               # du/dt (px per px)
        mid_row = 0.5 * (i0 + i1 - 1)
        shift = float(np.polyval(cf, mid_row - tm))              # centroid offset at the middle of the extent

    # endpoints (native px), padded by half a median window; extended to the line end when the trail reaches it
    padt = hwm * step + par['pad_length_px']
    t0 = ie0 * step - padt
    t1 = ie1 * step + padt
    line_len = nt * step
    open0, open1 = bool(t0 < par['median_px']), bool(t1 > line_len - par['median_px'])   # reaches the strip end
    if open0:
        t0 = -step
    if open1:
        t1 = line_len + 2 * step
    pc = ps + (cen - U2) * n
    e0, e1 = pc + t0 * d, pc + t1 * d
    out = dict(reason='', theta=float(np.arctan2(n[1], n[0])), rho=float((pc[0] - cx) * n[0] + (pc[1] - cy) * n[1]),
               x0=float(e0[0]), y0=float(e0[1]), x1=float(e1[0]), y1=float(e1[1]),
               length=float(length), persistence=persistence, snr=tot, fwhm=fwhm, half_width=hw,
               peak_sigma=float(peak / np.sqrt(step)), peak_adu=float(peak * sloc), line_length=float(line_len),
               open0=open0, open1=open1)
    # corrected line from the centroid fit: through the centroid at the middle of the extent, tilted by `tilt`
    pmid = ps + ((0.5 * (i0 + i1 - 1) + 0.5) * step - 0.5) * d + shift * n
    d2 = d + tilt * n
    d2 /= np.hypot(*d2)
    n2 = np.array([d2[1], -d2[0]])
    out['_fit'] = (float(np.arctan2(n2[1], n2[0])), float((pmid[0] - cx) * n2[0] + (pmid[1] - cy) * n2[1]),
                   float(abs(tilt) * length), float(abs(shift - (cen - U2))))
    if par.get('debug'):
        out['_strip'] = R0.astype(np.float32)
        out['_strip_meta'] = dict(i0=i0, i1=i1, ie0=ie0, ie1=ie1, cen=int(cen), step=step, U=U2, prof=prof.astype(np.float32),
                                  snr_row=snr_row.astype(np.float32))
    return out


def _measure(img, bad, B, skip, theta, rho, par, trange=None):
    """Refine a candidate line on the native image and measure extent/width. theta [rad], rho [native px].

    1. shear search in a wide strip (clipped sums) for the angle and offset;
    2. strip along that line after a running median along the line (window `median_px`: stars are short along the
       line, a trail must persist for more than half a window) -> extent, signal-to-noise, cross profile;
    3. straight-line fit of the trail centroid over the extent; when it moves the line by more than `refit_px`
       the strip is taken again along the fitted line.
    """
    ny, nx = img.shape
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    step = par['step']
    out = {'ok': False, 'reason': ''}

    # ---- 1. wide strip, shear search for the angle / offset (clipped sums, rows grouped by `grp`)
    U = par['search_halfwidth']
    seg = _clip_line(theta, rho, cx, cy, nx, ny)
    if seg is None:
        out['reason'] = 'outside'
        return out
    p0, d, n, ta, tb = seg
    if trange is not None:                                       # only a stretch of the line (along-line range, px)
        ta, tb = max(ta, trange[0]), min(tb, trange[1])
    nt = max(0, int((tb - ta) // step))
    grp = par['search_group']
    if nt < 4 * grp:
        out['reason'] = 'short_line'
        return out
    ps = p0 + ta * d
    P = _strip(img, bad, B, skip, ps[0], ps[1], d[0], d[1], n[0], n[1], nt, step, U)
    R = P - bn.nanmedian(P, axis=1)[:, None]
    sig = _MAD * bn.nanmedian(np.abs(R))
    if not np.isfinite(sig) or sig <= 0:
        out['reason'] = 'no_noise'
        return out
    fin = np.isfinite(R)
    Z = np.clip(np.where(fin, R, 0.0) / sig, -par['zclip'], par['zclip'])
    ng = nt // grp
    Zg = Z[:ng * grp].reshape(ng, grp, -1).sum(axis=1).astype(np.float32)
    Wg = fin[:ng * grp].reshape(ng, grp, -1).sum(axis=1).astype(np.float32)
    gmid = 0.5 * (ng - 1)
    dmax = np.deg2rad(par['search_angle_deg'])
    nd = int(2 * np.ceil(dmax * nt * step / 2.0) + 1)          # 1 px steps at the strip ends
    nd = min(max(nd, 3), par['search_max_steps'])
    deltas = np.linspace(-dmax, dmax, nd)
    Q = _shear_search(Zg, Wg, (np.tan(deltas) * step * grp).astype(np.float32), gmid)
    Qs = Q.copy()
    Qs[:, 1:] += Q[:, :-1]
    Qs[:, :-1] += Q[:, 1:]
    Qs[:, :2] = 0
    Qs[:, -2:] = 0
    k, j = np.unravel_index(np.argmax(Qs), Qs.shape)
    delta, u0 = deltas[k], j - U
    pm = ps + ((gmid + 0.5) * grp - 0.5) * step * d + u0 * n
    d2 = d * np.cos(delta) + n * np.sin(delta)
    n2 = np.array([d2[1], -d2[0]])
    theta2 = np.arctan2(n2[1], n2[0])
    rho2 = (pm[0] - cx) * n2[0] + (pm[1] - cy) * n2[1]

    # ---- 2./3. profile along the refined line; once more along the centroid fit when that moves the line
    m = _profile(img, bad, B, skip, theta2, rho2, par, trange)
    if m['reason']:
        out['reason'] = m['reason']
        return out
    refit = False
    th_f, rho_f, drift, dshift = m['_fit']
    if m['snr'] >= 0.5 * par['min_snr'] and (drift > par['refit_px'] or dshift > par['refit_px']):
        m2 = _profile(img, bad, B, skip, th_f, rho_f, par, trange)
        if not m2['reason'] and m2['snr'] >= 0.8 * m['snr']:
            m, refit = m2, True
    m.pop('_fit', None)
    out.update(m)
    out['refit'] = refit
    out['at_search_limit'] = bool(k == 0 or k == nd - 1)
    tot, length, persistence, fwhm = m['snr'], m['length'], m['persistence'], m['fwhm']
    e = par['edge_px']
    xa, xb, ya, yb = min(m['x0'], m['x1']), max(m['x0'], m['x1']), min(m['y0'], m['y1']), max(m['y0'], m['y1'])
    if xb < e or xa > nx - 1 - e or yb < e or ya > ny - 1 - e:   # runs inside the ignored border of the image
        out['reason'] = 'edge'
    elif tot < par['min_snr']:
        out['reason'] = 'low_snr'
    elif length < par['min_length_px'] or not length >= par['min_aspect'] * (fwhm if np.isfinite(fwhm) else 0.0):
        out['reason'] = 'short'
    elif persistence < par['min_persistence']:
        out['reason'] = 'low_persistence'
    elif not np.isfinite(fwhm):
        out['reason'] = 'not_a_ridge'
    elif fwhm < par['min_fwhm_px'] or fwhm > par['max_fwhm_px']:
        out['reason'] = 'width'
    else:
        out['ok'] = True
    return out


# ----------------------------------------------------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------------------------------------------------
DEFAULTS = dict(
    bin=16,                    # detection binning (native px)
    bkg_mesh_px=256,           # local background mesh (native px)
    edge_px=32,                # ignored border (native px)
    star_thresh=3.5,           # connected components above this (local sigma) are sources
    zclip=3.5,                 # clip of the detection image (local sigma)
    blob_min_area=4,           # components with at least this many binned px ...
    blob_min_thickness=1.6,    # ... and area / bounding-box diagonal above this are masked as sources
    comp_max_thickness=4.0,    # area / length (binned px) of a thin component (direct trail candidate)
    theta_step_deg=None,       # default: 6 / diagonal rad (1.5 binned px smear at the ends)
    min_path_px=1500,          # shortest line through the image that is searched (native px)
    rho_filter_px=500,         # running-median high-pass along rho (native px)
    radon_thresh=6.5,          # peak threshold in the normalised Radon map
    max_candidates=8,
    seg_min_length_px=250,     # bright thin component -> direct candidate
    seg_min_elong=6.0,
    seg_search_angle_deg=2.0,
    remove_margin_px=24,       # extra half-width removed from the detection image around an accepted trail
    nms_theta_deg=3.0, nms_rho_px=240,
    max_neighbours=4,          # after an accepted trail the same strip is measured again (parallel trails next to it)
    # faint partial trails: weaker Radon peaks whose signal is concentrated in a part of the line
    faint_radon_thresh=3.5,    # Radon peaks down to this are looked at (0 or >= radon_thresh: off)
    faint_max_peaks=200,
    faint_run_px=(1504, 2000, 2496, 3008, 4000, 6000), faint_run_stride_px=128,
    faint_win_thresh=5.5,      # excess of the best run over the rest of its line (binned image, noise units)
    faint_ridge_thresh=6.0,    # ... and over the same stretch of the parallel lines next to it
    faint_side_lines=10,       # parallel lines on each side (3 binned px apart)
    faint_max_candidates=2,    # at most this many are measured on the native image (best first)
    faint_check_pad_px=512, faint_check_max_px=3600, faint_fine_halfwidth=16, faint_fine_angle_deg=0.25,
    faint_min_length_px=1500, faint_min_persistence=0.75,    # acceptance of those and of the neighbours
    n_threads=1,
    # measurement on the native image
    step=8,                    # strip sampling along the line (native px, block mean)
    search_halfwidth=72, search_angle_deg=1.5, search_group=4, search_max_steps=301,
    profile_halfwidth=64, sum_halfwidth=4,
    median_px=200,             # running median along the line: a trail must persist for more than half of it
    row_snr=2.5,               # a row of the strip belongs to the trail above this (after the running median)
    row_rel=0.2,               # ... and above this fraction of the level at the brightest part
    gap_px=400, refit_px=1.0,
    min_snr=9.0, min_length_px=300, min_aspect=25.0, min_persistence=0.45, min_fwhm_px=1.5, max_fwhm_px=40.0,
    wing_floor_sigma=0.05, wing_nsig=2.0, pad_width_px=2, min_halfwidth_px=5, pad_length_px=32,
)


def find_trails(image, make_mask=True, return_debug=False, **kwargs):
    """Find linear trails in a single frame.

    Returns (mask, trails, info): mask is a bool array (True = trail) or None when no trail was found (or
    make_mask=False); trails is a list of dicts (theta [deg], rho [px from centre], endpoints x0,y0,x1,y1 [px, 0-based],
    length, fwhm, half_width [px], snr, persistence, source); info has timings and the tested candidates.
    """
    par = dict(DEFAULTS)
    par.update(kwargs)
    tim = {}
    t_start = t0 = time.perf_counter()
    img = np.ascontiguousarray(image, dtype=np.float32)
    ny, nx = img.shape
    skip = np.zeros((ny, nx), np.uint8)             # bands of the accepted trails (= the mask); zero pages until used
    B = int(par['bin'])
    nyb, nxb = ny // B, nx // B

    # ---- 1. binned detection image in units of the local noise
    b = cv2.resize(img[:nyb * B, :nxb * B], (nxb, nyb), interpolation=cv2.INTER_AREA)
    tim['bin'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    m = max(4, int(round(par['bkg_mesh_px'] / B)))
    bg, sg = _grid_stats(b, m)
    r = b - bg
    valid = np.isfinite(r)
    e = max(1, int(np.ceil(par['edge_px'] / B)))
    valid[:e] = False
    valid[-e:] = False
    valid[:, :e] = False
    valid[:, -e:] = False
    r[~valid] = np.nan
    r -= bn.nanmedian(r, axis=1)[:, None]          # row pattern
    r -= bn.nanmedian(r, axis=0)[None, :]          # column pattern
    z = r / sg
    z[~valid] = 0.0
    tim['background'] = time.perf_counter() - t0

    # ---- 2. sources: compact components are masked, thin long ones are kept (clipped)
    t0 = time.perf_counter()
    lab, n = ndi.label(z > par['star_thresh'], structure=np.ones((3, 3), bool))
    seg_cands = []
    star = np.zeros((nyb, nxb), bool)
    if n:
        area, bx0, bx1, by0, by1, mom = _label_stats(lab, n)
        a = np.maximum(area, 1).astype(float)
        L = np.hypot(bx1 - bx0 + 1, by1 - by0 + 1)
        mx, my = mom[:, 0] / a, mom[:, 1] / a
        cxx = mom[:, 2] / a - mx ** 2 + 1 / 12.
        cyy = mom[:, 3] / a - my ** 2 + 1 / 12.
        cxy = mom[:, 4] / a - mx * my
        tr = cxx + cyy
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - (cxx * cyy - cxy ** 2), 0))
        elong = np.sqrt((tr / 2 + disc) / np.maximum(tr / 2 - disc, 1 / 12.))
        phi = 0.5 * np.arctan2(2 * cxy, cxx - cyy)              # direction of the major axis
        # long thin components: direct trail candidates (bright trails), never masked
        seg = (L >= par['seg_min_length_px'] / B) & (area <= par['comp_max_thickness'] * L) \
            & (elong >= par['seg_min_elong'])
        seg[0] = False
        # blobs (bright stars, galaxies) are masked; small or thin components stay, clipped: a faint trail breaks
        # into short thin pieces at the threshold and must not be masked as sources
        blob = (area >= par['blob_min_area']) & (area > par['blob_min_thickness'] * L) & ~seg
        blob[0] = False
        star = cv2.dilate(blob[lab].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        valid &= ~star
        sel = np.flatnonzero(seg)
        for i in sel[np.argsort(-area[sel])][:4]:
            th = phi[i] + np.pi / 2
            rho_b = (mx[i] - 0.5 * (nxb - 1)) * np.cos(th) + (my[i] - 0.5 * (nyb - 1)) * np.sin(th)
            seg_cands.append((float(th), float(rho_b), float(elong[i]), float(L[i] * B)))
    tim['sources'] = time.perf_counter() - t0

    cxb, cyb = 0.5 * (nxb - 1), 0.5 * (nyb - 1)
    # binned centre -> native centre: x_native = (x_b + 0.5) * B - 0.5
    off_x = (cxb + 0.5) * B - 0.5 - 0.5 * (nx - 1)
    off_y = (cyb + 0.5) * B - 0.5 - 0.5 * (ny - 1)
    trails, tested = [], []

    def measure(c, par_c, mres=None):
        """Measure a candidate (or take the measurement `mres`); an accepted new trail goes into `skip` at once (later
        candidates are measured without it) and its binned-pixel band is returned, else None."""
        if mres is None:
            th = c['theta']
            rho = c['rho'] + off_x * np.cos(th) + off_y * np.sin(th)
            mres = _measure(img, star, B, skip, th, rho, par_c)
        rec = dict(c)
        rec.update(mres)
        rec['theta_in_deg'] = float(np.rad2deg(c['theta']))
        tested.append(rec)
        if not mres.get('ok'):
            return None
        for t in trails:                   # what is left of an accepted trail just outside its band (same stretch)
            dth_ = abs(((mres['theta'] - t['theta_rad'] + np.pi / 2) % np.pi) - np.pi / 2)
            same_dir = np.cos(mres['theta'] - t['theta_rad']) > 0
            drho = abs(mres['rho'] - (t['rho'] if same_dir else -t['rho']))
            if dth_ < np.deg2rad(1.0) and drho < t['half_width'] + par['min_halfwidth_px']:
                tx, ty = t['x1'] - t['x0'], t['y1'] - t['y0']
                tl = max(np.hypot(tx, ty), 1e-9)
                a = sorted(((mres[kx] - t['x0']) * tx + (mres[ky] - t['y0']) * ty) / tl
                           for kx, ky in (('x0', 'y0'), ('x1', 'y1')))
                if min(a[1], tl) - max(a[0], 0.0) > 0.5 * (a[1] - a[0]):
                    rec['duplicate'] = True
                    return None
        tr = {k: v for k, v in rec.items() if not k.startswith('_')}
        tr['theta_rad'] = mres['theta']
        tr['theta'] = float(np.rad2deg(mres['theta']) % 180.0)
        trails.append(tr)
        p0 = np.array([tr['x0'], tr['y0']])
        p1 = np.array([tr['x1'], tr['y1']])
        d = (p1 - p0) / max(np.hypot(*(p1 - p0)), 1e-9)
        nrm = np.array([d[1], -d[0]]) * tr['half_width']
        poly = np.array([p0 + nrm, p1 + nrm, p1 - nrm, p0 - nrm])
        cv2.fillPoly(skip, [np.round(poly).astype(np.int32)], 1)
        f = lambda v: (v + 0.5) / B - 0.5
        return _band_pixels((nyb, nxb), f(tr['x0']), f(tr['y0']), f(tr['x1']), f(tr['y1']),
                            (tr['half_width'] + par['remove_margin_px']) / B + 1.0)

    par_nb = dict(par)                                             # neighbours and faint candidates: stricter
    par_nb['min_length_px'] = par['faint_min_length_px']
    par_nb['min_persistence'] = par['faint_min_persistence']

    def test(c, par_c, mres=None):
        """Measure a candidate and, when it is accepted, the same strip again for trails next to it (parallel trails
        closer than the search half-width, or a further stretch of the same line). Returns the binned band(s)."""
        band = measure(c, par_c, mres)
        if band is None:
            return None
        par_n = dict(par_nb)
        par_n['search_angle_deg'] = max(par_c['search_angle_deg'], par['search_angle_deg'])
        c2 = dict(c)
        c2['source'] = 'neighbour'
        for _ in range(int(par['max_neighbours'])):
            b2 = measure(c2, par_n)
            if b2 is None:
                break
            band |= b2
        return band

    # ---- 3. bright thin components first; accepted trails are removed from the detection image
    t0 = time.perf_counter()
    par_seg = dict(par)
    par_seg['search_angle_deg'] = par['seg_search_angle_deg']
    for th, rho_b, el, Ln in seg_cands:
        band = test(dict(source='segment', theta=th, rho=rho_b * B, elong=el, seg_length=Ln), par_seg)
        if band is not None:
            valid &= ~band
    tim['measure_segments'] = time.perf_counter() - t0

    # ---- 4. clipped-sum Radon transform
    t0 = time.perf_counter()
    zc = np.clip(z, -par['zclip'], par['zclip'])
    zc[~valid] = 0.0
    wf = valid.astype(np.float32)
    diag = float(np.hypot(nxb, nyb))
    dth = par['theta_step_deg']
    dth = np.rad2deg(6.0 / diag) if dth is None else float(dth)
    nth = int(np.ceil(180.0 / dth))
    thetas = np.arange(nth) * (np.pi / nth)
    cos, sin = np.cos(thetas).astype(np.float32), np.sin(thetas).astype(np.float32)
    nrho = int(np.ceil(diag)) + 5
    nthr = int(par['n_threads'])
    if nthr > 1:
        chunks = np.array_split(np.arange(nth), nthr)
        with ThreadPoolExecutor(nthr) as ex:
            res = list(ex.map(lambda idx: _radon(zc, wf, cos[idx], sin[idx], nrho), chunks))
        S = np.concatenate([x[0] for x in res])
        N = np.concatenate([x[1] for x in res])
    else:
        S, N = _radon(zc, wf, cos, sin, nrho)
    tim['radon'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    nmin = par['min_path_px'] / B
    blk = max(4, int(round(par['rho_filter_px'] / B)))
    Zm, zsc = _znorm(S, N, nmin, blk)
    radon_max = float(Zm.max())
    tim['normalise'] = time.perf_counter() - t0

    # ---- 5. Radon peaks: measure each; an accepted trail is removed from the sums, a rejected one is suppressed
    t0 = time.perf_counter()
    r0 = 0.5 * (nrho - 1) + 0.5
    kth = max(1, int(round(par['nms_theta_deg'] / np.rad2deg(np.pi / nth))))
    krho = max(3, int(round(par['nms_rho_px'] / B)))
    kacc = max(3, int(np.ceil(par['search_halfwidth'] / B)) + 1)  # around an accepted trail: only its search strip
    boxes = []

    def suppress(Zw, k, i, kr):
        for kk in range(k - kth, k + kth + 1):                    # theta wraps with rho flipped
            if 0 <= kk < nth:
                Zw[kk, max(0, i - kr):i + kr + 1] = 0
            else:
                im = nrho - 1 - i
                Zw[kk % nth, max(0, im - kr):im + kr + 1] = 0

    Zw = Zm.copy()
    for _ in range(int(par['max_candidates'])):
        k, i = np.unravel_index(np.argmax(Zw), Zw.shape)
        v = float(Zw[k, i])
        if v < par['radon_thresh']:
            break
        band = test(dict(source='radon', theta=float(thetas[k]), rho=float((i + 0.5 - r0) * B), radon_snr=v), par)
        boxes.append((k, i, krho if band is None else kacc))
        if band is not None:
            band &= valid
            ys, xs = np.nonzero(band)
            _radon_points(xs.astype(np.float32), ys.astype(np.float32), zc[ys, xs], wf[ys, xs],
                          np.float32(cxb), np.float32(cyb), cos, sin, S, N, np.float32(-1.0))
            valid &= ~band
            zc[band] = 0.0
            wf[band] = 0.0
            Zw, zsc = _znorm(S, N, nmin, blk)
            for kb, ib, kr in boxes:
                suppress(Zw, kb, ib, kr)
        else:
            suppress(Zw, k, i, krho)
    tim['measure_radon'] = time.perf_counter() - t0

    # ---- 5b. faint partial trails: weaker Radon peaks, kept when a part of the line carries the signal (a trail much
    #      shorter than the path through the image is diluted in the full-line sum) and that part stands out against
    #      the same stretch of parallel lines next to it; measured with stricter limits
    t0 = time.perf_counter()
    n_peaks = 0
    pre = []
    if 0 < par['faint_radon_thresh'] < par['radon_thresh']:
        mx = cv2.dilate(Zw, np.ones((2 * kth + 1, 2 * kacc + 1), np.uint8))
        pk = np.flatnonzero((Zw >= par['faint_radon_thresh']) & (Zw == mx))
        pk = pk[np.argsort(-Zw.ravel()[pk])][:int(par['faint_max_peaks'])]
        n_peaks = int(pk.size)
        runs = np.array([max(2, int(round(v / B))) for v in par['faint_run_px']], np.int64)
        stride = max(1, int(round(par['faint_run_stride_px'] / B)))
        offs = np.arange(-int(par['faint_side_lines']), int(par['faint_side_lines']) + 1, dtype=np.float64) * 3.0
        on = offs == 0

        def pretest(k, i):
            rho_b = np.float32(i + 0.5 - r0)
            w, j0, ln = _line_runs(zc, wf, cos[k], sin[k], rho_b, runs, stride)
            scl = float(zsc[k]) if np.isfinite(zsc[k]) else 1.0     # noise of 3-px line sums at this angle (>= 1)
            w = float(w) / scl
            if ln == 0 or w < par['faint_win_thresh']:
                return w, 0.0, j0, ln
            v = _run_offsets(zc, wf, cos[k], sin[k], rho_b, j0, ln, offs)
            sd = v[~on]
            sd = sd[np.isfinite(sd)]
            if sd.size < 8 or not np.isfinite(v[on][0]):
                return w, 0.0, j0, ln
            return w, float((v[on][0] - np.median(sd)) / scl), j0, ln

        for p in pk:
            k, i = divmod(int(p), nrho)
            w, rg, j0, ln = pretest(k, i)
            if w >= par['faint_win_thresh'] and rg >= par['faint_ridge_thresh']:
                pre.append((rg, w, k, i, j0, ln))
        pre.sort(reverse=True)
        par_fine = dict(par_nb)                                    # full-line measurement around a checked line
        par_fine['search_halfwidth'] = par['faint_fine_halfwidth']
        par_fine['search_angle_deg'] = par['faint_fine_angle_deg']
        pad = par['faint_check_pad_px']
        nmeas = 0
        for rg, w, k, i, j0, ln in pre:
            if nmeas >= int(par['faint_max_candidates']):
                break
            if nmeas:                                               # the accepted trails are gone from zc by now
                w, rg, j0, ln = pretest(k, i)
                if w < par['faint_win_thresh'] or rg < par['faint_ridge_thresh']:
                    continue
            nmeas += 1
            # the stretch of the run first (cheap); the whole line only when the trail reaches an end of the stretch
            c = dict(source='faint', theta=float(thetas[k]), rho=float((i + 0.5 - r0) * B),
                     radon_snr=float(Zw[k, i]), win_snr=w, ridge_snr=rg)
            rho_n = c['rho'] + off_x * np.cos(c['theta']) + off_y * np.sin(c['theta'])
            tmid_, thalf = (j0 + 0.5 * ln) * B, min(0.5 * ln * B + pad, 0.5 * par['faint_check_max_px'])
            chk = _measure(img, star, B, skip, c['theta'], rho_n, par_nb, (tmid_ - thalf, tmid_ + thalf))
            if chk.get('ok'):
                if chk['open0'] or chk['open1']:
                    full = _measure(img, star, B, skip, chk['theta'], chk['rho'], par_fine)
                    if full.get('ok'):
                        chk = full
                c['theta'] = chk['theta']                           # the neighbours are searched around this line
                c['rho'] = chk['rho'] - off_x * np.cos(chk['theta']) - off_y * np.sin(chk['theta'])
            band = test(c, par_nb, chk)
            if band is not None:
                band &= valid
                valid &= ~band
                zc[band] = 0.0
                wf[band] = 0.0
    tim['measure_faint'] = time.perf_counter() - t0

    # ---- 6. mask
    t0 = time.perf_counter()
    mask = skip.view(bool) if (make_mask and trails) else None     # filled trail by trail above
    tim['mask'] = time.perf_counter() - t0
    tim['total'] = time.perf_counter() - t_start
    for t in trails:
        t.pop('theta_rad', None)
    info = dict(timing=tim, candidates=tested, n_theta=nth, n_rho=nrho, binned_shape=(nyb, nxb),
                radon_max=radon_max, n_components=int(n),
                extra=dict(n_faint_peaks=n_peaks, n_faint_pre=len(pre)))
    for c in tested:
        if not return_debug:
            c.pop('_strip', None)
            c.pop('_strip_meta', None)
    if return_debug:
        info['debug'] = dict(z=z, zc=zc, valid=valid, Zm=Zm, thetas=thetas)
    return mask, trails, info
