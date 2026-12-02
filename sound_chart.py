from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_PDM_RATE = 44_100
DEFAULT_PLAYSOUND_RATE = 11_025
DEFAULT_TILE_MS = 100.0
DEFAULT_VOLUME_MAX = 100
DEFAULT_GAIN = 1.35
DEFAULT_PERCENTILE = 99.5
DENSITY_CENTER = 0.5
DENSITY_SPAN = 0.49
DEFAULT_MAX_DENSITY = 0.98
DEFAULT_MAX_TILES = 100_000
DEFAULT_ENV_MS = 10.0
DEFAULT_GATE_DB = -60.0
PCM_CHUNK_SAMPLES = 1_000_000
ACTION_CHUNK = 50_000
ANGLE_BLOCK = 200_000


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def decode_mono_f32(
    source: Path, raw_path: Path, rate: int, highpass: float = 0.0, lowpass: float = 0.0
) -> int:
    # Each filter is applied twice: two 2-pole stages = 4th order (24 dB/oct).
    chain = []
    if highpass > 0:
        chain += [f"highpass=f={highpass:g}"] * 2
    if lowpass > 0:
        chain += [f"lowpass=f={lowpass:g}"] * 2
    filters = ["-af", ",".join(chain)] if chain else []
    run_ffmpeg([
        "-i", str(source),
        "-ac", "1",
        "-ar", str(rate),
        *filters,
        "-f", "f32le",
        str(raw_path),
    ])
    size = raw_path.stat().st_size
    if size % 4:
        raise RuntimeError("Decoded PCM size is not aligned to float32 samples")
    return size // 4


def estimate_abs_percentile(pcm: np.memmap, percentile: float) -> float:
    # Keep normalization cheap even for very large source files.
    # Up to ~2 million evenly spaced samples are enough for this use case.
    n = len(pcm)
    if n == 0:
        return 1.0
    step = max(1, n // 2_000_000)
    sampled = np.abs(np.asarray(pcm[::step], dtype=np.float64))
    value = float(np.percentile(sampled, percentile))
    return max(value, 1e-12)


class Envelope:
    """Look-ahead peak envelope of the soft-clipped signal.

    Block peaks are max-filtered with their neighbours and linearly
    interpolated between block centres, which guarantees env[n] >= |y[n]|.
    """

    def __init__(self, centers: np.ndarray, values: np.ndarray) -> None:
        self.centers = centers
        self.values = values

    def at(self, start: int, end: int) -> np.ndarray:
        idx = np.arange(start, end, dtype=np.float64)
        return np.interp(idx, self.centers, self.values)


def soft_clip(x: np.ndarray, *, scale: float, gain: float) -> np.ndarray:
    return np.tanh(gain * np.asarray(x, dtype=np.float64) / scale)


def compute_envelope(pcm: np.memmap, *, scale: float, gain: float, block: int) -> Envelope:
    n = len(pcm)
    blocks = -(-n // block)
    peaks = np.zeros(blocks, dtype=np.float64)
    chunk = max(block, (PCM_CHUNK_SAMPLES // block) * block)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        y = np.abs(soft_clip(pcm[start:end], scale=scale, gain=gain))
        pad = (-len(y)) % block
        if pad:
            y = np.concatenate([y, np.zeros(pad)])
        b0 = start // block
        peaks[b0:b0 + len(y) // block] = y.reshape(-1, block).max(axis=1)

    held = peaks.copy()
    held[1:] = np.maximum(held[1:], peaks[:-1])
    held[:-1] = np.maximum(held[:-1], peaks[1:])
    centers = np.arange(blocks, dtype=np.float64) * block + (block - 1) / 2.0
    return Envelope(centers, held)


def base_density(
    pcm: np.memmap,
    start: int,
    end: int,
    *,
    scale: float,
    gain: float,
    env: Envelope | None,
    gate: float,
) -> np.ndarray:
    """Pulse density before max-density scaling.

    classic  (env is None): 0.5 + 0.49*y      -> silence = 50% density
    adaptive               : (env + y) / 2    -> silence = 0 density
    """
    y = soft_clip(pcm[start:end], scale=scale, gain=gain)
    if env is None:
        return DENSITY_CENTER + DENSITY_SPAN * np.clip(y, -1.0, 1.0)
    e = env.at(start, end)
    d = 0.5 * (e + y)
    d[e < gate] = 0.0
    return np.clip(d, 0.0, 1.0)


def expected_pulses(pcm: np.memmap, **kw) -> float:
    total = 0.0
    for start in range(0, len(pcm), PCM_CHUNK_SAMPLES):
        end = min(start + PCM_CHUNK_SAMPLES, len(pcm))
        total += float(base_density(pcm, start, end, **kw).sum())
    return total


def encode_pdm_hits(
    pcm: np.memmap,
    hit_path: Path,
    *,
    scale: float,
    gain: float,
    env: Envelope | None,
    gate: float,
    density_scale: float,
) -> int:
    """Encode mono PCM into first-order 1-bit PDM pulse positions.

    Hit sample indices are written as raw int64 values so the program does not
    need to keep millions of Python integers in memory.
    """
    total_hits = 0
    accumulator = 0.0

    with hit_path.open("wb") as out:
        for start in range(0, len(pcm), PCM_CHUNK_SAMPLES):
            end = min(start + PCM_CHUNK_SAMPLES, len(pcm))
            density = base_density(
                pcm, start, end, scale=scale, gain=gain, env=env, gate=gate
            )
            if env is not None:
                density *= density_scale

            cumulative = accumulator + np.cumsum(density, dtype=np.float64)
            levels = np.floor(cumulative).astype(np.int64)

            pulse = np.empty(len(levels), dtype=bool)
            pulse[0] = levels[0] > 0
            pulse[1:] = levels[1:] > levels[:-1]

            local = np.flatnonzero(pulse).astype(np.int64)
            if len(local):
                (local + start).tofile(out)
                total_hits += len(local)

            if len(cumulative):
                accumulator = float(cumulative[-1] - math.floor(cumulative[-1]))

    return total_hits


def drop_isolated_hits(
    hit_path: Path, vol_path: Path | None, count: int, max_gap: int
) -> int:
    """Remove hits that are more than max_gap samples away from both neighbours.

    Such a pulse repeats slower than the lowest audible frequency, so it is
    heard as a lone click instead of part of a tone. Streams in chunks (works
    for hundreds of millions of hits) and returns the new hit count.
    """
    if count == 0:
        return 0
    # Plain reads instead of np.memmap: on Windows a mapped file stays locked
    # and cannot be replaced afterwards.
    def read(path: Path, dtype: str, lo: int, hi: int) -> np.ndarray:
        size = np.dtype(dtype).itemsize
        return np.fromfile(path, dtype=dtype, count=hi - lo, offset=lo * size)

    out_h = hit_path.with_suffix(".kept")
    out_v = vol_path.with_suffix(".kept") if vol_path else None
    kept = 0
    with out_h.open("wb") as fh, (out_v.open("wb") if out_v else open(os.devnull, "wb")) as fv:
        for start in range(0, count, PCM_CHUNK_SAMPLES):
            end = min(start + PCM_CHUNK_SAMPLES, count)
            lo = max(0, start - 1)
            hi = min(count, end + 1)
            h = read(hit_path, "<i8", lo, hi).astype(np.int64)
            cur = h[start - lo:start - lo + (end - start)]
            # time -1 is the neighbour before the first hit; a virtual hit
            # beyond max_gap follows the last one.
            prev = np.concatenate([[-1], cur[:-1]]) if start == 0 else h[:end - start]
            nxt = h[start - lo + 1:] if end < count else np.concatenate(
                [cur[1:], [cur[-1] + max_gap + 1]])
            keep = ~(((cur - prev) > max_gap) & ((nxt - cur) > max_gap))
            cur[keep].astype("<i8").tofile(fh)
            if vol_path is not None:
                read(vol_path, "<i2", start, end)[keep].astype("<i2").tofile(fv)
            kept += int(keep.sum())
    os.replace(out_h, hit_path)
    if out_v:
        os.replace(out_v, vol_path)
    return kept


def bpm_for_gap_f(rate: int, gap: float) -> float:
    return 60.0 * rate / gap


def bpm_for_gap(rate: int, gap: int) -> float:
    return 60.0 * rate / max(1, int(gap))


def make_settings(
    *,
    source: Path,
    title: str,
    artist: str,
    hitsound: str,
    silence_name: str,
    rate: int,
    floors: int,
    initial_bpm: float,
    hitsound_volume: int = 100,
    description: str | None = None,
) -> dict:
    return {
        "version": 15,
        "artist": artist,
        "specialArtistType": "None",
        "artistPermission": "",
        "song": title,
        "author": "ADOFAISoundCharting",
        "separateCountdownTime": "Enabled",
        "previewImage": "",
        "previewIcon": "",
        "previewIconColor": "003f52",
        "previewSongStart": 0,
        "previewSongDuration": 10,
        "seizureWarning": "Disabled",
        "levelDesc": description or (
            f"{rate} Hz 1-bit PDM Sound Charting reconstruction, "
            f"{floors:,} straight tiles. Background audio is silent."
        ),
        "levelTags": "Sound Charting, Hz Chart, 1-bit, PDM, straight",
        "artistLinks": "",
        "speedTrialAim": 0,
        "difficulty": 1,
        "requiredMods": [],
        "songFilename": silence_name,
        "bpm": initial_bpm,
        "volume": 100,
        "offset": 0,
        "pitch": 100,
        "hitsound": hitsound,
        "hitsoundVolume": hitsound_volume,
        "countdownTicks": 0,
        "trackColorType": "Single",
        "trackColor": "debb7b",
        "secondaryTrackColor": "ffffff",
        "trackColorAnimDuration": 2,
        "trackColorPulse": "None",
        "trackPulseLength": 10,
        "trackStyle": "Standard",
        "trackTexture": "",
        "trackTextureScale": 1,
        "trackGlowIntensity": 100,
        "trackAnimation": "None",
        "beatsAhead": 3,
        "trackDisappearAnimation": "None",
        "beatsBehind": 4,
        "backgroundColor": "000000",
        "showDefaultBGIfNoImage": "Enabled",
        "showDefaultBGTile": "Enabled",
        "defaultBGTileColor": "101010",
        "defaultBGShapeType": "Default",
        "defaultBGShapeColor": "ffffff",
        "bgImage": "",
        "bgImageColor": "ffffff",
        "parallax": [100, 100],
        "bgDisplayMode": "FitToScreen",
        "lockRot": "Disabled",
        "loopBG": "Disabled",
        "unscaledSize": 100,
        "relativeTo": "Player",
        "position": [0, 0],
        "rotation": 0,
        "zoom": 100,
        "pulseOnFloor": "Enabled",
        "bgVideo": "",
        "loopVideo": "Disabled",
        "vidOffset": 0,
        "floorIconOutlines": "Disabled",
        "stickToFloors": "Disabled",
    }


def write_zero_angles(f, count: int) -> None:
    block = ",".join(["0"] * ANGLE_BLOCK)
    full, rem = divmod(count, ANGLE_BLOCK)
    for i in range(full):
        if i:
            f.write(",")
        f.write(block)
    if rem:
        if full:
            f.write(",")
        f.write(",".join(["0"] * rem))


ANGLE_MIN = 90.0
ANGLE_MAX = 270.0


def angle_path(
    gaps: np.ndarray, base_gap: float, base_angle: float = 180.0
) -> tuple[np.ndarray, np.ndarray]:
    """Turn angle (deg) and speed multiplier for each gap at the base BPM.

    At the base BPM a gap of g samples is 180 * g / base_gap degrees.
    While the angle is < 90 the speed and the angle are doubled; while it is
    > 270 both are halved. Travel time = angle/180 * 60/(bpm*mult) is unchanged.
    """
    theta = base_angle * gaps.astype(np.float64) / base_gap
    mult = np.ones_like(theta)
    small = theta < ANGLE_MIN
    if small.any():
        k = np.ceil(np.log2(ANGLE_MIN / theta[small]))
        mult[small] = 2.0 ** k
    big = theta > ANGLE_MAX
    if big.any():
        k = np.ceil(np.log2(theta[big] / ANGLE_MAX))
        mult[big] = 2.0 ** -k
    theta = theta * mult
    # Guard against log2 rounding at the boundaries.
    for _ in range(2):
        lo = theta < ANGLE_MIN
        theta[lo] *= 2.0
        mult[lo] *= 2.0
        hi = theta > ANGLE_MAX
        theta[hi] *= 0.5
        mult[hi] *= 0.5
    return theta, mult


def alternative_angles(theta: np.ndarray, mult: np.ndarray):
    """Second valid (angle, multiplier) per floor, NaN where there is none.

    90..135 deg can also be played as 180..270 at double speed, and 180..270
    as 90..135 at half speed; 135..180 has only one form.
    """
    alt_t = np.full_like(theta, np.nan)
    alt_m = np.full_like(mult, np.nan)
    lo = theta <= 135.0
    hi = theta >= 180.0
    alt_t[lo], alt_m[lo] = theta[lo] * 2.0, mult[lo] * 2.0
    alt_t[hi], alt_m[hi] = theta[hi] * 0.5, mult[hi] * 0.5
    return alt_t, alt_m


def tile_positions(theta: np.ndarray) -> np.ndarray:
    """Positions of floors 1.. for an angle path (floor 0 at the origin)."""
    a = np.radians(np.concatenate([[0.0], np.cumsum(180.0 - theta)]))
    return np.cumsum(np.c_[np.cos(a), np.sin(a)], axis=0)


def overlap_ratio(theta: np.ndarray) -> float:
    """Fraction of floors that land on a grid cell another floor already used."""
    pos = tile_positions(theta)
    cells = np.round(pos).astype(np.int64)
    key = cells[:, 0] * 4_294_967_296 + cells[:, 1]
    return 1.0 - len(np.unique(key)) / max(1, len(key))


STEER_GRID_BITS = 12          # hashed occupancy grid 4096 x 4096 (wraps around)
STEER_RECENT = 4              # the last few floors never count as overlap
STEER_SPEED_PENALTY = 0.05    # cost of one extra SetSpeed vs. one overlap
STEER_SPREAD = 0.0            # reward per tile of distance from the start


def steer_angles(
    theta: np.ndarray,
    mult: np.ndarray,
    depth: int,
    progress: bool = True,
    spread: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick, at every floor that has two valid angles, the one whose future is
    least overlapping: all 2^depth combinations of the next `depth` choice
    floors are tried (the look-ahead is the cut-off) and the first half of the
    best combination is committed before searching again.

    Cost = floors landing on an already-used cell (ignoring the last few
    floors) + a small penalty per speed change.
    """
    spread_w = STEER_SPREAD if spread is None else spread
    theta = theta.copy()
    mult = mult.copy()
    alt_t, alt_m = alternative_angles(theta, mult)
    choices = np.flatnonzero(~np.isnan(alt_t))
    n = len(theta)
    if not len(choices) or depth <= 0:
        return theta, mult

    size = 1 << STEER_GRID_BITS
    mask = size - 1
    grid = np.full((size, size), -1_000_000, dtype=np.int64)
    combos = {}

    # State before gap i: heading of floor i, position of floor i+1.
    heading = 0.0
    pos = np.array([1.0, 0.0])
    grid[0, 0] = 0
    grid[1, 0] = 1
    prev_logm = 0.0
    done = 0  # next gap index not yet committed
    ci = 0
    commit = max(1, depth // 2)
    total = len(choices)
    next_report = 0

    def walk(g0: int, g1: int) -> None:
        nonlocal heading, pos, prev_logm
        if g1 <= g0:
            return
        hd = heading + np.cumsum(180.0 - theta[g0:g1])
        r = np.radians(hd)
        pts = pos + np.cumsum(np.c_[np.cos(r), np.sin(r)], axis=0)
        cells = np.round(pts).astype(np.int64) & mask
        grid[cells[:, 0], cells[:, 1]] = np.arange(g0 + 2, g1 + 2)
        heading = float(np.mod(hd[-1], 360.0))
        pos = pts[-1]
        prev_logm = float(np.log2(mult[g1 - 1]))

    while ci < total:
        if progress and ci >= next_report:
            print(f"      steering {ci / total:6.1%}", end="\r", flush=True)
            next_report = ci + max(1, total // 200)
        c = choices[ci:ci + depth]
        k = len(c)
        g0 = int(c[0])
        g1 = min(n, int(c[-1]) + 1 + STEER_RECENT)
        walk(done, g0)
        done = g0

        if k not in combos:
            combos[k] = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(bool)
        bits = combos[k]
        L = g1 - g0
        th = np.broadcast_to(theta[g0:g1], (len(bits), L)).copy()
        lm = np.broadcast_to(np.log2(mult[g0:g1]), (len(bits), L)).copy()
        cols = c - g0
        th[:, cols] = np.where(bits, alt_t[c], theta[c])
        lm[:, cols] = np.where(bits, np.log2(alt_m[c]), np.log2(mult[c]))

        hd = heading + np.cumsum(180.0 - th, axis=1)
        r = np.radians(hd)
        pts = pos + np.stack(
            [np.cumsum(np.cos(r), axis=1), np.cumsum(np.sin(r), axis=1)], axis=2
        )
        cells = np.round(pts).astype(np.int64) & mask
        last = grid[cells[..., 0], cells[..., 1]]
        idx = np.arange(g0 + 2, g1 + 2)
        overlaps = ((idx - last) > STEER_RECENT).sum(axis=1)
        changes = (np.diff(np.c_[np.full(len(bits), prev_logm), lm], axis=1) != 0).sum(axis=1)
        spread = np.hypot(pts[:, -1, 0], pts[:, -1, 1])
        best = int(np.argmin(
            overlaps + STEER_SPEED_PENALTY * changes - spread_w * spread
        ))

        m = min(commit, k)
        pick = bits[best, :m]
        sel = c[:m][pick]
        theta[sel], mult[sel] = alt_t[sel], alt_m[sel]
        g_end = int(c[m]) if m < k else int(c[-1]) + 1
        walk(g0, g_end)
        done = g_end
        ci += m

    walk(done, n)
    if progress:
        print(" " * 40, end="\r")
    return theta, mult


# Triangular lattice: direction d (0..5) = 60*d degrees; axial unit steps.
LATTICE_DIRS = np.array([(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)], dtype=np.int64)
LATTICE_SAMPLES_PER_BEAT = 3   # 1 sample = 60 deg at the base BPM
LATTICE_OUTSIDE_COST = 3.0     # per floor outside the target shape
LATTICE_TWIRL_COST = 0.05      # per Twirl event
STREAM_FLOORS = 5_000_000      # above this, lattice charts skip steering and stream


def gap_histogram(hits: np.memmap, top: int) -> np.ndarray:
    """Histogram of gaps (clipped to top+1), computed in chunks."""
    hist = np.zeros(top + 2, dtype=np.int64)
    n = len(hits)
    for start in range(0, n - 1, PCM_CHUNK_SAMPLES):
        end = min(start + PCM_CHUNK_SAMPLES, n - 1)
        g = np.diff(np.asarray(hits[start:end + 1], dtype=np.int64))
        hist += np.bincount(np.clip(g, 0, top + 1), minlength=top + 2)
    return hist


def choose_lattice_unit(
    gaps: np.ndarray | None, ndirs: int, max_unit: int = 4096, hist: np.ndarray | None = None
) -> int:
    """Samples per lattice step (360/ndirs deg) that lets the most gaps turn
    naturally, i.e. gap = k * unit with 1 <= k <= ndirs - 1 (no SetSpeed)."""
    if hist is None:
        g = gaps.astype(np.int64)
        if not len(g):
            return 1
        top = int(min(g.max(), max_unit * (ndirs - 1)))
        hist = np.bincount(np.clip(g, 0, top + 1), minlength=top + 2)
    top = len(hist) - 2
    best_u, best = 1, -1
    for u in range(1, max(1, top // 1) + 1):
        qs = np.arange(1, ndirs) * u
        qs = qs[qs <= top]
        if not len(qs):
            break
        score = int(hist[qs].sum())
        if score > best:
            best_u, best = u, score
    return best_u


def natural_turn(gaps: np.ndarray, unit: int, ndirs: int) -> np.ndarray:
    """k for gaps that are a whole number (1..ndirs-1) of lattice units, else -99."""
    g = gaps.astype(np.int64)
    q, r = np.divmod(g, unit)
    return np.where((r == 0) & (q >= 1) & (q <= ndirs - 1), q, -99)


def lattice_plan(gaps: np.ndarray, unit: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Turn k (in 60 deg units, 1..5) and speed multiplier per gap.

    At the base BPM one lattice unit (`unit` samples) is 60 deg, so a gap of
    k units (k = 1..5) plays at the base speed. Other gaps go straight (k = 3)
    with the speed set to 3*unit/gap, which keeps every floor on the lattice.
    """
    g = gaps.astype(np.int64)
    k0 = natural_turn(g, unit, 6)
    k = np.where(k0 > 0, k0, 3).astype(np.int64)
    mult = np.where(k0 > 0, 1.0, 3.0 * unit / np.maximum(g, 1))
    return k, mult


def koch_order(radius: float) -> int:
    """Deepest order whose smallest edge is still >= ~4 lattice steps."""
    side = radius * math.sqrt(3)
    return max(0, int(math.floor(math.log(max(side / 4.0, 1.0), 3))))


def koch_polygon(radius: float, order: int) -> np.ndarray:
    """Koch snowflake vertices (x, y), circumradius of the base triangle = radius."""
    ang = np.radians([90.0, 210.0, 330.0])
    pts = np.c_[radius * np.cos(ang), radius * np.sin(ang)]
    rot = np.array([[0.5, math.sqrt(3) / 2], [-math.sqrt(3) / 2, 0.5]])  # -60 deg
    for _ in range(order):
        a = pts
        b = np.roll(pts, -1, axis=0)
        d = (b - a) / 3.0
        p1 = a + d
        p3 = a + 2 * d
        p2 = p1 + d @ rot.T  # bump outward for clockwise-ordered vertices
        pts = np.stack([a, p1, p2, p3], axis=1).reshape(-1, 2)
    return pts


class _LatticeMask:
    """Precomputed inside/outside table on the lattice (scanline fill)."""

    def __init__(self, poly: np.ndarray) -> None:
        h = math.sqrt(3) / 2
        ymin, ymax = poly[:, 1].min(), poly[:, 1].max()
        xmin, xmax = poly[:, 0].min(), poly[:, 0].max()
        r0 = int(math.floor(ymin / h)) - 1
        r1 = int(math.ceil(ymax / h)) + 1
        q0 = int(math.floor(xmin - r1 / 2)) - 2
        q1 = int(math.ceil(xmax - r0 / 2)) + 2
        self.q0, self.r0 = q0, r0
        self.mask = np.zeros((q1 - q0 + 1, r1 - r0 + 1), dtype=bool)
        a = poly
        b = np.roll(poly, -1, axis=0)
        qs = np.arange(q0, q1 + 1)
        for r in range(r0, r1 + 1):
            y = r * h
            cross = ((a[:, 1] <= y) & (b[:, 1] > y)) | ((b[:, 1] <= y) & (a[:, 1] > y))
            if not cross.any():
                continue
            aa, bb = a[cross], b[cross]
            xs = np.sort(aa[:, 0] + (y - aa[:, 1]) * (bb[:, 0] - aa[:, 0]) / (bb[:, 1] - aa[:, 1]))
            x = qs + 0.5 * r
            self.mask[:, r - r0] = (np.searchsorted(xs, x) % 2) == 1

    def contains(self, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        i = q - self.q0
        j = r - self.r0
        ok = (i >= 0) & (i < self.mask.shape[0]) & (j >= 0) & (j < self.mask.shape[1])
        out = np.zeros(np.shape(q), dtype=bool)
        out[ok] = self.mask[i[ok], j[ok]]
        return out


_MASKS: dict = {}


def in_shape(q: np.ndarray, r: np.ndarray, shape: str, radius: float) -> np.ndarray:
    if shape == "koch":
        key = (shape, round(radius, 6))
        if key not in _MASKS:
            _MASKS[key] = _LatticeMask(koch_polygon(radius, koch_order(radius)))
        return _MASKS[key].contains(np.asarray(q), np.asarray(r))
    x = q + 0.5 * r
    y = r * (math.sqrt(3) / 2)
    if shape == "circle":
        return x * x + y * y <= radius * radius
    h = radius / 2
    c30, s30 = math.sqrt(3) / 2, 0.5
    up = (-y <= h) & (c30 * x + s30 * y <= h) & (-c30 * x + s30 * y <= h)
    down = (y <= h) & (c30 * x - s30 * y <= h) & (-c30 * x - s30 * y <= h)
    return up | down


def shape_radius(n: int, shape: str, fill: float) -> float:
    """Radius whose shape holds about n / fill lattice points."""
    pts = n / max(fill, 1e-6)
    if shape == "circle":  # lattice density 2/sqrt(3) per unit area
        return math.sqrt(pts * math.sqrt(3) / (2 * math.pi))
    if shape == "koch":  # area 8/5 of the base triangle -> 2.4 R^2 points
        return math.sqrt(pts / 2.4)
    return math.sqrt(pts / 2)  # hexagram area sqrt(3) R^2 -> 2 R^2 points


def steer_lattice(
    k: np.ndarray, depth: int, shape: str, radius: float, progress: bool = True
) -> np.ndarray:
    """Choose where to Twirl so the lattice walk stays inside the shape and
    avoids revisiting cells. Twirling flips the rotation, which turns k into
    6 - k with the same timing. All 2^depth toggle combinations of the next
    `depth` turning floors are simulated; the best first half is committed.

    Returns a bool array: Twirl on the floor of gap i.
    """
    n = len(k)
    twirl = np.zeros(n, dtype=bool)
    choices = np.flatnonzero(k != 3)
    if not len(choices) or depth <= 0:
        return twirl

    bits_n = STEER_GRID_BITS
    mask = (1 << bits_n) - 1
    grid = np.full((1 << bits_n, 1 << bits_n), -1_000_000, dtype=np.int64)
    combos = {}
    turn3 = 3 - k  # direction change for clockwise rotation

    # State before gap i: direction of floor i, cell of floor i+1, rotation.
    d = 0
    cell = LATTICE_DIRS[0].copy()
    spin = 1
    grid[0, 0] = 0
    grid[cell[0] & mask, cell[1] & mask] = 1
    done = 0
    ci = 0
    total = len(choices)
    commit = max(1, depth // 2)
    next_report = 0

    def walk(g0: int, g1: int) -> None:
        nonlocal d, cell, spin
        if g1 <= g0:
            return
        flips = np.cumsum(twirl[g0:g1])
        sp = spin * np.where(flips % 2 == 1, -1, 1)
        dirs = np.mod(d + np.cumsum(sp * turn3[g0:g1]), 6)
        pts = cell + np.cumsum(LATTICE_DIRS[dirs], axis=0)
        grid[pts[:, 0] & mask, pts[:, 1] & mask] = np.arange(g0 + 2, g1 + 2)
        d = int(dirs[-1])
        cell = pts[-1]
        spin = int(sp[-1])

    while ci < total:
        if progress and ci >= next_report:
            print(f"      steering {ci / total:6.1%}", end="\r", flush=True)
            next_report = ci + max(1, total // 200)
        c = choices[ci:ci + depth]
        kk = len(c)
        g0 = int(c[0])
        g1 = min(n, int(c[-1]) + 1 + STEER_RECENT)
        walk(done, g0)
        done = g0
        if kk not in combos:
            combos[kk] = ((np.arange(1 << kk)[:, None] >> np.arange(kk)) & 1).astype(bool)
        bits = combos[kk]
        L = g1 - g0
        tog = np.zeros((len(bits), L), dtype=np.int64)
        tog[:, c - g0] = bits
        sp = spin * np.where(np.cumsum(tog, axis=1) % 2 == 1, -1, 1)
        dirs = np.mod(d + np.cumsum(sp * turn3[g0:g1], axis=1), 6)
        steps = LATTICE_DIRS[dirs]
        q = cell[0] + np.cumsum(steps[..., 0], axis=1)
        r = cell[1] + np.cumsum(steps[..., 1], axis=1)
        last = grid[q & mask, r & mask]
        idx = np.arange(g0 + 2, g1 + 2)
        overlaps = ((idx - last) > STEER_RECENT).sum(axis=1)
        outside = (~in_shape(q, r, shape, radius)).sum(axis=1)
        cost = overlaps + LATTICE_OUTSIDE_COST * outside + LATTICE_TWIRL_COST * bits.sum(axis=1)
        best = int(np.argmin(cost))
        m = min(commit, kk)
        twirl[c[:m][bits[best, :m]]] = True
        g_end = int(c[m]) if m < kk else int(c[-1]) + 1
        walk(g0, g_end)
        done = g_end
        ci += m

    walk(done, n)
    if progress:
        print(" " * 40, end="\r")
    return twirl


def koch_directions(order: int, seg: int) -> np.ndarray:
    """Lattice direction (0..5) of every unit step around a Koch snowflake.

    Clockwise traversal, bumps outward: each edge F -> F + F - - F + F, i.e.
    sub-edge offsets [0, +1, -1, 0] per base-4 digit; the three sides are
    rotated by -2 (120 deg clockwise). Each edge is `seg` steps long.
    """
    i = np.arange(4 ** order)
    rel = np.array([0, 1, -1, 0])
    d = np.zeros(len(i), dtype=np.int64)
    for _ in range(order):
        d += rel[i % 4]
        i //= 4
    side = np.concatenate([d, d - 2, d - 4])
    return np.repeat(np.mod(side, 6), seg)


def lsystem_directions(
    axiom: str, rules: dict, order: int, ndirs: int, seg: int = 1
) -> np.ndarray:
    """Directions (0..ndirs-1) of every 'F'-type step of an L-system curve.

    '+' turns +1 (counter-clockwise), '-' turns -1; only 'F' draws a unit step.
    """
    text = axiom
    for _ in range(order):
        text = "".join(rules.get(ch, ch) for ch in text)
    raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    turn = np.where(raw == ord("+"), 1, np.where(raw == ord("-"), -1, 0))
    heading = np.cumsum(turn)
    draws = raw == ord("F")
    return np.repeat(np.mod(heading[draws], ndirs), seg)


# Closed Hilbert loop (Moore curve): fills a square, laps join seamlessly.
MOORE = ("LFL+F+LFL+F", {"L": "-RF+LFL+FR-", "R": "+LF-RFR-FL+"})
# Gosper curve (flowsnake), 60 deg: fills a snowflake-like island.
# (X/Y form: only F draws; this variant is self-avoiding on the lattice.)
GOSPER = ("XF", {"X": "X+YF++YF-FX--FXFX-YF+", "Y": "-FX+YFYF++YF+FX--FX-Y"})


def curve_lap(curve: str, order: int, seg: int) -> tuple[np.ndarray, int]:
    """One lap of unit-step directions and the lattice size (4 or 6)."""
    if curve == "koch":
        return koch_directions(order, seg), 6
    if curve == "hilbert":
        axiom, rules = MOORE
        return lsystem_directions(axiom, rules, max(order - 1, 0), 4, seg), 4
    if curve == "gosper":
        axiom, rules = GOSPER
        d = lsystem_directions(axiom, rules, order, 6, seg)
        # Open curve: walk it, U-turn, walk it back (ping-pong laps).
        return np.concatenate([d, np.mod(d[::-1] + 3, 6)]), 6
    raise ValueError(curve)


def curve_lap_length(curve: str, order: int, seg: int) -> int:
    if curve == "koch":
        return 3 * 4 ** order * seg
    if curve == "hilbert":
        return 4 ** order * seg          # Moore curve of order n: 4^n steps
    return 7 ** order * seg              # Gosper one way (fit so it is not retraced)


def auto_curve_order(curve: str, floors: int, seg: int) -> int:
    order = 1
    while curve_lap_length(curve, order + 1, seg) <= floors:
        order += 1
    return order


def auto_curve_fit(curve: str, floors: int, max_seg: int = 8) -> tuple[int, int]:
    """(order, segment) whose single lap covers the chart most completely.

    Picks the lap closest to `floors` without exceeding it; ties go to the
    higher order (finer detail).
    """
    best = (1, 1)
    best_len = 0
    order = 1
    while curve_lap_length(curve, order, 1) <= floors:
        seg = min(max_seg, floors // curve_lap_length(curve, order, 1))
        length = curve_lap_length(curve, order, seg)
        if length >= best_len:
            best, best_len = (order, seg), length
        order += 1
    return best


def trace_curve(gaps: np.ndarray, lap: np.ndarray, ndirs: int, unit: int = 1):
    """Put every floor exactly on a repeating lattice curve.

    One sample is 360/ndirs degrees at the base BPM, so a gap g turns k = g
    units; Twirl mirrors k to ndirs - k. The needed turn t comes from the
    curve. Natural (or mirrored) turns are used when they match, flipping the
    rotation only when that makes them match; otherwise the floor keeps its
    rotation and gets a SetSpeed (mult = k/gap). A U-turn uses k = ndirs.

    Returns k, mult, twirl (bool per gap).
    """
    half = ndirs // 2
    n = len(gaps)
    dirs = lap[np.arange(n + 1) % len(lap)]
    t = np.mod(np.diff(dirs) + half, ndirs) - half      # -half..half-1
    g = gaps.astype(np.int64)
    k0 = natural_turn(g, unit, ndirs)
    cw_ok = k0 == half - t
    ccw_ok = k0 == half + t
    forced = np.where(cw_ok & ~ccw_ok, 1, np.where(ccw_ok & ~cw_ok, -1, 0))
    idx = np.where(forced != 0, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    spin = np.where(idx >= 0, forced[np.maximum(idx, 0)], 1)
    twirl = np.diff(np.concatenate([[1], spin])) != 0
    k = half - spin * t
    k = np.where(k <= 0, k + ndirs, k)                  # U-turn: full 360
    mult = k * unit / np.maximum(g, 1)
    return k.astype(np.int64), mult, twirl


def trace_koch(gaps: np.ndarray, order: int, seg: int):
    """Put every floor exactly on a Koch snowflake outline (repeating laps).

    The turn needed at each floor comes from the outline. A gap's natural turn
    (k = gap, at the base speed) is used when it or its Twirl mirror (6 - k)
    matches; the rotation is only flipped (Twirl) when that makes it match.
    Otherwise the floor keeps its rotation and gets a SetSpeed (mult = k/gap)
    so the required angle plays in the same time.

    Returns k, mult, twirl (bool per gap).
    """
    n = len(gaps)
    lap = koch_directions(order, seg)
    dirs = lap[np.arange(n + 1) % len(lap)]       # exit direction of floors 0..n
    t = np.mod(np.diff(dirs) + 3, 6) - 3          # needed turn, -2..2 (never 3)
    g = gaps.astype(np.int64)
    k0 = np.where(g <= 5, g, -99)
    cw_ok = k0 == 3 - t
    ccw_ok = k0 == 3 + t
    forced = np.where(cw_ok & ~ccw_ok, 1, np.where(ccw_ok & ~cw_ok, -1, 0))
    # Forward-fill the forced rotations; start clockwise.
    idx = np.where(forced != 0, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    spin = np.where(idx >= 0, forced[np.maximum(idx, 0)], 1)
    twirl = np.diff(np.concatenate([[1], spin])) != 0
    k = 3 - spin * t
    mult = k / np.maximum(g, 1)
    return k.astype(np.int64), mult, twirl


def lattice_angles(k: np.ndarray, twirl: np.ndarray, ndirs: int = 6) -> np.ndarray:
    """Absolute angleData (multiples of 360/ndirs) for floors 0..n (n = len(k))."""
    spin = np.where(np.cumsum(twirl) % 2 == 1, -1, 1)
    dirs = np.mod(np.cumsum(spin * (ndirs // 2 - k)), ndirs)
    return np.concatenate([[0], dirs * (360 // ndirs)]).astype(np.int64)


SQUARE_DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], dtype=np.int64)


def lattice_cells(k: np.ndarray, twirl: np.ndarray, ndirs: int = 6) -> np.ndarray:
    dirs = lattice_angles(k, twirl, ndirs) // (360 // ndirs)
    table = LATTICE_DIRS if ndirs == 6 else SQUARE_DIRS
    return np.cumsum(table[dirs], axis=0)


def write_angles(f, n: int, theta: np.ndarray | None, absolute: np.ndarray | None = None) -> None:
    """angleData: floor 0 plus one entry per hit floor (len(hits) values).

    Straight path: all zeros. Angle path: the game computes the turn on floor j
    as mod(a[j-1] - a[j] - 180, 360) (exit = 90 - angleData, entry = previous
    exit + 180, clockwise), so a[j] = a[j-1] + 180 - theta[j].
    """
    if absolute is not None:
        for c in range(0, n, ANGLE_BLOCK):
            if c:
                f.write(",")
            f.write(",".join(map(str, absolute[c:c + ANGLE_BLOCK].tolist())))
        return
    if theta is None:
        write_zero_angles(f, n)
        return
    f.write("0")
    carry = 0.0
    for start in range(0, n - 1, PCM_CHUNK_SAMPLES):
        end = min(start + PCM_CHUNK_SAMPLES, n - 1)
        a = np.mod(carry + np.cumsum(180.0 - theta[start:end]), 360.0)
        carry = float(a[-1])
        for c in range(0, len(a), ANGLE_BLOCK):
            f.write(",")
            f.write(",".join("%.4f" % x for x in a[c:c + ANGLE_BLOCK].tolist()))


def write_actions(
    f,
    hits: np.memmap,
    rate: int,
    *,
    volumes: np.memmap | None = None,
    hitsound: str = "Sidestick",
    base_gap: float | None = None,
    mult: np.ndarray | None = None,
    twirl: np.ndarray | None = None,
    speed_fn=None,
) -> tuple[int, int]:
    """Write SetSpeed (and optionally SetHitsound) events for a hit timeline.

    Floor j (j >= 1) is the hit at sample hits[j-1]. In ADOFAI the speed of
    floor j governs the travel floor j -> j+1 (scrLevelMaker
    .CalculateFloorEntryTimes), so the gap hits[j] - hits[j-1] goes on floor j.
    A SetHitsound on floor j sets the volume of the hit *on* floor j
    (scrConductor.PlayHitTimes), so volumes[j-1] goes on floor j.
    Events are only written where the value changes.
    """
    n = len(hits)
    speed_count = 0
    volume_count = 0
    first = True
    base_bpm = 60.0 * rate / base_gap if base_gap is not None else None
    prev_speed = base_bpm if base_bpm is not None else -1.0
    prev_vol = int(volumes[0]) if volumes is not None and n else -1
    speed_fmt = (
        '{"floor":%d,"eventType":"SetSpeed","speedType":"Bpm",'
        '"beatsPerMinute":%.12g,"bpmMultiplier":1,"angleOffset":0}'
    )
    vol_fmt = (
        '{"floor":%d,"eventType":"SetHitsound","gameSound":"Hitsound","hitsound":'
        + json.dumps(hitsound)
        + ',"hitsoundVolume":%d}'
    )

    for start in range(0, n, PCM_CHUNK_SAMPLES):
        end = min(start + PCM_CHUNK_SAMPLES, n)
        floors = np.arange(start + 1, end + 1, dtype=np.int64)  # floor of each hit

        # Speed for floor j (travel to j+1): hits[j] - hits[j-1], for j < n.
        h = np.asarray(hits[start:min(end + 1, n)], dtype=np.int64)
        gaps = np.diff(h)  # gaps[i] belongs to floor start+1+i
        if speed_fn is not None:
            speeds = speed_fn(gaps)
        elif base_bpm is None:
            speeds = 60.0 * rate / gaps
        else:
            speeds = base_bpm * mult[start:start + len(gaps)]
        s_prev = np.concatenate([[prev_speed], speeds[:-1]]) if len(speeds) else speeds
        sp_idx = np.flatnonzero(speeds != s_prev)
        if len(speeds):
            prev_speed = float(speeds[-1])

        if volumes is not None:
            v = np.asarray(volumes[start:end], dtype=np.int64)
            v_prev = np.concatenate([[prev_vol], v[:-1]])
            vo_idx = np.flatnonzero(v != v_prev)
            prev_vol = int(v[-1])
        else:
            vo_idx = np.empty(0, dtype=np.int64)
        tw_idx = (
            np.flatnonzero(twirl[start:start + len(gaps)])
            if twirl is not None else np.empty(0, dtype=np.int64)
        )

        for c0 in range(0, len(floors), ACTION_CHUNK):
            c1 = c0 + ACTION_CHUNK
            sp = sp_idx[(sp_idx >= c0) & (sp_idx < c1)]
            vo = vo_idx[(vo_idx >= c0) & (vo_idx < c1)]
            items = [(int(i), 0, speed_fmt % (floors[i], speeds[i]))
                     for i in sp.tolist()]
            items += [(int(i), 1, vol_fmt % (floors[i], int(v[i]))) for i in vo.tolist()]
            tw = tw_idx[(tw_idx >= c0) & (tw_idx < c1)]
            items += [(int(i), 2, '{"floor":%d,"eventType":"Twirl"}' % floors[i])
                      for i in tw.tolist()]
            if not items:
                continue
            items.sort()
            if not first:
                f.write(",")
            f.write(",".join(t for _, _, t in items))
            first = False
            speed_count += len(sp)
            volume_count += len(vo)

    return speed_count, volume_count


PATH_LETTERS = {6: "RTGLFB", 4: "RULD"}  # pathData chars for 0, 60/90, ... deg


def write_lattice_stream(f, hits: np.memmap, unit: int, ndirs: int, path_format: str) -> None:
    """Directions of a clockwise lattice walk without Twirls, streamed.

    Gap = k*unit (k = 1..ndirs-1) turns k units; anything else goes straight.
    """
    n = len(hits)
    half = ndirs // 2
    letters = np.frombuffer(PATH_LETTERS[ndirs].encode(), dtype=np.uint8)
    step = 360 // ndirs
    d = 0
    if path_format == "pathdata":
        f.write(PATH_LETTERS[ndirs][0])
    else:
        f.write("0")
    for start in range(0, n - 1, PCM_CHUNK_SAMPLES):
        end = min(start + PCM_CHUNK_SAMPLES, n - 1)
        g = np.diff(np.asarray(hits[start:end + 1], dtype=np.int64))
        k0 = natural_turn(g, unit, ndirs)
        k = np.where(k0 > 0, k0, half)
        dirs = np.mod(d + np.cumsum(half - k), ndirs)
        d = int(dirs[-1])
        if path_format == "pathdata":
            f.write(letters[dirs].tobytes().decode("ascii"))
        else:
            f.write(",")
            f.write(",".join(map(str, (dirs * step).tolist())))


def write_chart(
    output: Path,
    hits: np.memmap,
    settings: dict,
    rate: int,
    *,
    volumes: np.memmap | None = None,
    hitsound: str = "Sidestick",
    base_gap: float | None = None,
    theta: np.ndarray | None = None,
    mult: np.ndarray | None = None,
    twirl: np.ndarray | None = None,
    absolute: np.ndarray | None = None,
    path_writer=None,
    path_format: str = "angledata",
    speed_fn=None,
) -> tuple[int, int]:
    with output.open("w", encoding="utf-8", buffering=1024 * 1024) as f:
        if path_format == "pathdata":
            f.write('{"pathData":"')
            path_writer(f)
            f.write('","settings":')
        else:
            f.write('{"angleData":[')
            if path_writer is not None:
                path_writer(f)
            else:
                write_angles(f, len(hits), theta, absolute)  # floor 0 + one per hit
            f.write('],"settings":')
        f.write(json.dumps(settings, ensure_ascii=False, separators=(",", ":")))
        f.write(',"actions":[')
        counts = write_actions(
            f, hits, rate, volumes=volumes, hitsound=hitsound, base_gap=base_gap,
            mult=mult, twirl=twirl, speed_fn=speed_fn,
        )
        f.write('],"decorations":[]}')
    return counts


def encode_multilevel_hits(
    pcm: np.memmap,
    hit_path: Path,
    vol_path: Path,
    *,
    volume_max: int,
    scale: float,
    gain: float,
    env: "Envelope | None",
    gate: float,
) -> int:
    """Multi-level first-order noise-shaped quantization to integer volumes.

    Writes the sample index (int64) and volume (int16) of every non-zero
    sample. Silence (volume 0) produces no hit.
    """
    total = 0
    acc = 0.0
    prev_level = 0
    with hit_path.open("wb") as hout, vol_path.open("wb") as vout:
        for start in range(0, len(pcm), PCM_CHUNK_SAMPLES):
            end = min(start + PCM_CHUNK_SAMPLES, len(pcm))
            target = base_density(
                pcm, start, end, scale=scale, gain=gain, env=env, gate=gate
            ) * volume_max
            cumulative = acc + np.cumsum(target, dtype=np.float64)
            levels = np.floor(cumulative + 0.5).astype(np.int64)
            volume = np.diff(levels, prepend=prev_level)
            shift = math.floor(cumulative[-1])
            acc = float(cumulative[-1] - shift)
            prev_level = int(levels[-1] - shift)

            idx = np.flatnonzero(volume > 0)
            if len(idx):
                (idx + start).astype("<i8").tofile(hout)
                volume[idx].astype("<i2").tofile(vout)
                total += len(idx)
    return total


def write_playsound_chart(
    output: Path,
    pcm: np.memmap,
    settings: dict,
    *,
    tiles: int,
    tile_len: int,
    start_floor: int,
    hitsound: str,
    volume_max: int,
    scale: float,
    gain: float,
    env: "Envelope | None",
    gate: float,
    compact: bool = False,
    play_duration: int = 0,
) -> tuple[int, int]:
    """Few straight tiles at a constant BPM; the audio is PlaySound events.

    Every sample n is a potential PlaySound at time n/rate. Its volume is a
    multi-level, first-order noise-shaped quantization of the target amplitude
    (0..volume_max). Zero-volume samples emit no event, so silence is free.

    Sample n lives on floor start_floor + n // tile_len with
    angleOffset = 180 * (n % tile_len) / tile_len (straight tile = 180 deg = 1 beat).
    """
    events = 0
    volume_sum = 0
    acc = 0.0
    prev_level = 0
    first = True
    # Field set/order copied from an editor-saved PlaySound event.
    # compact=True drops the fields left at their editor defaults.
    # playDuration (ms, int) makes the game call SetScheduledEndTime, so each
    # voice dies after that time. Concurrent voices ~= events/s * duration;
    # with the full clip length thousands of AudioSources overlap and Unity
    # culls most of them.
    if compact:
        head = (
            '{"floor":%d,"eventType":"PlaySound","hitsound":'
            + json.dumps(hitsound)
            + (',"playDuration":%d' % play_duration if play_duration else "")
            + ',"hitsoundVolume":%d,"angleOffset":%.7g}'
        )
    else:
        head = (
            '{"floor":%d,"eventType":"PlaySound","hitsound":'
            + json.dumps(hitsound)
            + ',"offset":0,"playDuration":%d,"pitch":100' % play_duration
            + ',"hitsoundVolume":%d,"angleOffset":%.7g,"eventTag":""}'
        )
    deg_per_sample = 180.0 / tile_len

    with output.open("w", encoding="utf-8", buffering=1024 * 1024) as f:
        f.write('{"angleData":[')
        write_zero_angles(f, tiles)
        f.write('],"settings":')
        f.write(json.dumps(settings, ensure_ascii=False, separators=(",", ":")))
        f.write(',"actions":[')

        for start in range(0, len(pcm), PCM_CHUNK_SAMPLES):
            end = min(start + PCM_CHUNK_SAMPLES, len(pcm))
            target = base_density(
                pcm, start, end, scale=scale, gain=gain, env=env, gate=gate
            ) * volume_max
            cumulative = acc + np.cumsum(target, dtype=np.float64)
            levels = np.floor(cumulative + 0.5).astype(np.int64)
            volume = np.diff(levels, prepend=prev_level)
            shift = math.floor(cumulative[-1])
            acc = float(cumulative[-1] - shift)
            prev_level = int(levels[-1] - shift)

            idx = np.flatnonzero(volume > 0)
            if not len(idx):
                continue
            n = idx + start
            floors = start_floor + n // tile_len
            offsets = (n % tile_len) * deg_per_sample
            vols = volume[idx]
            volume_sum += int(vols.sum())

            for c in range(0, len(idx), ACTION_CHUNK):
                part = ",".join(
                    head % (fl, v, off)
                    for fl, v, off in zip(
                        floors[c:c + ACTION_CHUNK].tolist(),
                        vols[c:c + ACTION_CHUNK].tolist(),
                        offsets[c:c + ACTION_CHUNK].tolist(),
                    )
                )
                if not first:
                    f.write(",")
                f.write(part)
                first = False
            events += len(idx)

        f.write('],"decorations":[]}')
    return events, volume_sum


def install_silence(path: Path, duration: float, tmpdir: Path) -> None:
    """Render the silent OGG in tmpdir, then copy it over the target.

    The target is often still open in ADOFAI / an editor (it is the chart's
    song file), which locks it on Windows. That must not throw away a chart
    that took minutes to write, so a locked target only produces a warning.
    """
    tmp = tmpdir / "silence.ogg"
    create_silence(tmp, duration)
    try:
        shutil.copyfile(tmp, path)
    except PermissionError:
        print()
        print(f"WARNING: could not write {path} (it is probably open in ADOFAI or an editor).")
        if path.exists():
            print("         Keeping the existing file; it may be shorter than this chart.")
        else:
            print("         The chart has no song file yet.")
        print("         Close the program and run again, or use a different -o name.")


def create_silence(path: Path, duration: float) -> None:
    run_ffmpeg([
        "-f", "lavfi",
        "-i", "anullsrc=r=48000:cl=stereo",
        "-t", f"{duration + 1.0:.6f}",
        "-c:a", "libvorbis",
        "-q:a", "0",
        str(path),
    ])


# The only choice a user makes: the shape of the route. Every shape uses the
# full pulse density (no tile limit) and overwrites existing output.
SHAPES: dict[str, tuple[str, dict]] = {
    "kuneku": ("くねくね (curvy path)", {}),
    "magic": ("魔法陣・六芒星 (hexagram)", {"path": "lattice"}),
    "circle": ("魔法陣・円 (circle)", {"path": "lattice", "shape": "circle"}),
    "koch": ("コッホ雪片の輪郭 (Koch snowflake)", {"path": "lattice", "trace": "koch"}),
    "hilbert": ("ヒルベルト曲線 (fills a square)", {"path": "lattice", "trace": "hilbert"}),
    "gosper": ("ゴスパー曲線 (fills an island)", {"path": "lattice", "trace": "gosper"}),
    "straight": ("直線 (straight)", {"path": "straight"}),
    "record": ("タイル数の記録狙い (1 MHz, ~430k tiles/s)",
               {"path": "lattice", "path_format": "pathdata", "rate": 1_000_000}),
}
SHAPE_DEFAULTS = {"max_tiles": 0, "force": True}


def pick_shape(value: str | None) -> str:
    """Shape from a name or menu number; asks interactively when missing."""
    names = list(SHAPES)
    if value is None:
        import sys

        if not sys.stdin.isatty():
            raise SystemExit("形を指定してください: " + ", ".join(names))
        print("形を選んでください:")
        for i, name in enumerate(names, 1):
            print(f"  {i}. {SHAPES[name][0]}")
        value = input("番号> ").strip()
    if value.isdigit() and 1 <= int(value) <= len(names):
        return names[int(value) - 1]
    if value in SHAPES:
        return value
    raise SystemExit(f"不明な形: {value} (選べるのは 1-{len(names)} か " + ", ".join(names) + ")")


def parse_args() -> argparse.Namespace:
    epilog = "形 (shape):\n" + "\n".join(
        f"  {i}. {name:<9} {SHAPES[name][0]}" for i, name in enumerate(SHAPES, 1)
    ) + "\n\n例:\n  python sound_chart.py song.mp3\n  python sound_chart.py song.mp3 magic"
    p = argparse.ArgumentParser(
        description="音声を入れて形を選ぶと、ヒットサウンドで音が鳴る ADOFAI 譜面を出力します。",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", type=Path, help="音声ファイル (mp3/ogg/wav など)")
    p.add_argument("route", nargs="?", metavar="shape", help="形の名前か番号 (省略するとメニュー)")
    p.add_argument("-o", "--output", type=Path, help="出力先 (省略時: <曲名>_<形>.adofai)")

    p.add_argument(
        "--engine",
        choices=("tiles", "playsound", "pdm"),
        default="pdm",
        help="pdm: one tile per 1-bit pulse, constant hitsound volume (default). "
        "tiles: one tile per sample, volume via SetHitsound (multi-level). "
        "playsound: few tiles, audio in PlaySound events (needs a renderer that "
        "handles PlaySound)",
    )
    p.add_argument(
        "--min-freq",
        type=float,
        default=20.0,
        help="Lowest audible frequency. The input is high-passed (4th order) here, "
        "and pdm/tiles pulses farther than 1/min-freq s from both neighbours "
        "are dropped. 0 = off",
    )
    p.add_argument(
        "--max-freq",
        type=float,
        default=20000.0,
        help="Highest audible frequency. The input is low-passed (4th order) here; "
        "skipped when >= rate/2 (the resampler already band-limits). 0 = off",
    )
    p.add_argument(
        "--path",
        choices=("angle", "lattice", "straight"),
        default="angle",
        help="angle: constant average BPM, gaps encoded as turn angles kept in "
        "90-270 deg by doubling/halving the speed. straight: all-straight route, "
        "every gap change is a SetSpeed (pdm/tiles engines)",
    )
    p.add_argument(
        "--steer-depth",
        type=int,
        default=4,
        help="angle path: look-ahead depth (choice floors) when choosing between "
        "the two valid angle/speed forms to avoid overlaps; tries 2^depth "
        "combinations per step. 0 = off",
    )
    p.add_argument(
        "--shape",
        choices=("hexagram", "circle", "koch"),
        default="hexagram",
        help="lattice path: region the Twirl steering keeps the path inside",
    )
    p.add_argument(
        "--trace",
        nargs="?",
        const="koch",
        choices=("koch", "hilbert", "gosper"),
        help="lattice path: put every floor ON a curve instead of steering: koch "
        "(snowflake outline), hilbert (closed Hilbert/Moore curve filling a square, "
        "90-deg lattice), gosper (flowsnake filling a snowflake-like island). "
        "Floors whose natural angle does not fit get a SetSpeed",
    )
    p.add_argument(
        "--curve-order",
        "--koch-order",
        dest="curve_order",
        type=int,
        help="--trace: curve order (default: largest whose lap fits in the chart)",
    )
    p.add_argument(
        "--curve-segment",
        "--koch-segment",
        dest="curve_segment",
        type=int,
        help="--trace: floors per smallest curve edge (default: chosen with the "
        "order so one lap covers the chart)",
    )
    p.add_argument(
        "--path-format",
        choices=("angledata", "pathdata"),
        default="angledata",
        help="pathdata writes the route as one letter per tile (R/T/G/L/F/B) instead "
        "of numbers; ~1 byte per tile, for huge charts. Lattice (no Twirl) and "
        "straight paths only",
    )
    p.add_argument(
        "--lattice-unit",
        type=int,
        help="lattice path: samples per lattice step (60 or 90 deg). Default: the "
        "unit that lets the most gaps turn without a SetSpeed",
    )
    p.add_argument(
        "--fill",
        type=float,
        default=3.0,
        help="lattice path: tiles per lattice point inside the shape (sets its size; "
        "higher = smaller, denser shape with a crisper outline)",
    )
    p.add_argument(
        "--base-angle",
        type=float,
        default=180.0,
        help="angle path: turn angle (deg) of an average-length gap at the base BPM. "
        "180 = average gap goes straight; e.g. 120 curls into loops, 240 curls the "
        "other way. Timing is unchanged",
    )
    p.add_argument(
        "--steer-spread",
        type=float,
        default=0.0,
        help="angle path: reward for moving away from the start while steering. "
        "Even 0.002 turns the path into a near-straight line; 0 keeps it a cloud",
    )
    p.add_argument(
        "--rate",
        type=int,
        help=f"Sample rate (default {DEFAULT_PLAYSOUND_RATE} for playsound, "
        f"{DEFAULT_PDM_RATE} for pdm). For playsound this is the max events/s",
    )
    p.add_argument(
        "--tile-ms",
        type=float,
        default=DEFAULT_TILE_MS,
        help="playsound: duration of one straight tile in milliseconds",
    )
    p.add_argument(
        "--play-duration",
        type=int,
        default=1,
        help="playsound: cut each PlaySound after this many ms (0 = full clip). "
        "Keeps concurrent voices ~= events/s * duration below Unity's voice limit",
    )
    p.add_argument(
        "--compact-events",
        action="store_true",
        help="playsound: omit offset/playDuration/pitch/eventTag (smaller JSON; "
        "only if the game accepts events without them)",
    )
    p.add_argument(
        "--volume-max",
        type=int,
        default=DEFAULT_VOLUME_MAX,
        help="playsound: PlaySound volume used for full-scale amplitude",
    )
    p.add_argument("--hitsound", default="Sidestick", help="ADOFAI hitsound name")
    p.add_argument("--title", help="ADOFAI song title")
    p.add_argument("--artist", help="ADOFAI artist field")
    p.add_argument("--gain", type=float, default=DEFAULT_GAIN, help="Soft-clip gain")
    p.add_argument(
        "--percentile",
        type=float,
        default=DEFAULT_PERCENTILE,
        help="Absolute-amplitude percentile used for normalization",
    )
    p.add_argument(
        "--mode",
        choices=("adaptive", "classic"),
        default="adaptive",
        help="adaptive: pulse density follows loudness (silence = no tiles). "
        "classic: fixed 50%% density bias (silence = Fs/2 tiles per second)",
    )
    p.add_argument(
        "--max-density",
        type=float,
        default=DEFAULT_MAX_DENSITY,
        help="adaptive: pulse density at full-scale envelope (0-1]",
    )
    p.add_argument(
        "--max-tiles",
        type=int,
        default=DEFAULT_MAX_TILES,
        help=f"pdm: lower the density so the chart has at most ~this many tiles "
        f"(default {DEFAULT_MAX_TILES:,}; 0 = no limit)",
    )
    p.add_argument(
        "--env-ms",
        type=float,
        default=DEFAULT_ENV_MS,
        help="adaptive: envelope block length in milliseconds",
    )
    p.add_argument(
        "--gate-db",
        type=float,
        default=DEFAULT_GATE_DB,
        help="adaptive: envelope below this level (dBFS after normalization) emits no tiles",
    )
    p.add_argument(
        "--silence-name",
        help="Silent OGG file name (default: <chart name>_silence.ogg)",
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    for action in p._actions:
        if action.dest not in ("help", "input", "route", "output"):
            action.help = argparse.SUPPRESS  # internal tuning knobs, not for users

    pre, _ = p.parse_known_args()
    shape = pick_shape(pre.route)
    p.set_defaults(**SHAPE_DEFAULTS, **SHAPES[shape][1])
    args = p.parse_args()
    args.shape_name = shape
    if args.output is None:
        args.output = args.input.with_name(f"{args.input.stem}_{shape}.adofai")
    return args


def main() -> int:
    args = parse_args()
    print(f"形: {SHAPES[args.shape_name][0]}")
    if args.rate is None:
        args.rate = DEFAULT_PDM_RATE if args.engine == "pdm" else DEFAULT_PLAYSOUND_RATE

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg was not found on PATH")
    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")
    if args.rate <= 0:
        raise SystemExit("--rate must be positive")
    if args.gain <= 0:
        raise SystemExit("--gain must be positive")
    if not 0 < args.percentile <= 100:
        raise SystemExit("--percentile must be in (0, 100]")
    if not 0 < args.max_density <= 1:
        raise SystemExit("--max-density must be in (0, 1]")
    if args.max_tiles < 0:
        raise SystemExit("--max-tiles must be >= 0")
    if args.max_tiles == 0 or args.engine != "pdm":
        args.max_tiles = None
    if args.env_ms <= 0:
        raise SystemExit("--env-ms must be positive")
    if args.tile_ms <= 0:
        raise SystemExit("--tile-ms must be positive")
    if args.volume_max <= 0:
        raise SystemExit("--volume-max must be positive")
    if args.volume_max > 100:
        raise SystemExit("--volume-max must be <= 100 (AudioSource volume is clamped to 1)")
    if args.play_duration < 0:
        raise SystemExit("--play-duration must be >= 0")

    output = args.output or args.input.with_name(args.input.stem + "_sound_chart.adofai")
    if output.suffix.lower() != ".adofai":
        output = output.with_suffix(".adofai")
    output.parent.mkdir(parents=True, exist_ok=True)
    silence = output.parent / (args.silence_name or f"{output.stem}_silence.ogg")

    if not args.force:
        existing = [p for p in (output, silence) if p.exists()]
        if existing:
            names = ", ".join(str(p) for p in existing)
            raise SystemExit(f"Output already exists: {names} (use --force to overwrite)")

    steps = 4 if args.engine == "playsound" else 5
    vol_path = None

    # ignore_cleanup_errors: on Windows a still-mapped temp file must not turn a
    # finished chart into a crash.
    with tempfile.TemporaryDirectory(
        prefix="adofai_sound_chart_", ignore_cleanup_errors=True
    ) as tmp:
        tmpdir = Path(tmp)
        raw_path = tmpdir / "audio.f32le"
        hit_path = tmpdir / "hits.i64"

        band = []
        if args.min_freq > 0:
            band.append(f"high-pass {args.min_freq:g} Hz")
        if 0 < args.max_freq < args.rate / 2:
            band.append(f"low-pass {args.max_freq:g} Hz")
        band_text = (", " + ", ".join(band)) if band else ""
        print(f"[1/{steps}] Decoding mono PCM at {args.rate:,} Hz{band_text}...")
        lowpass = args.max_freq if 0 < args.max_freq < args.rate / 2 else 0.0
        sample_count = decode_mono_f32(
            args.input, raw_path, args.rate, args.min_freq, lowpass
        )
        if sample_count == 0:
            raise SystemExit("Decoded audio is empty")
        duration = sample_count / args.rate
        pcm = np.memmap(raw_path, dtype="<f4", mode="r", shape=(sample_count,))

        print(f"[2/{steps}] Estimating normalization...")
        scale = estimate_abs_percentile(pcm, args.percentile)
        print(f"      abs p{args.percentile:g} = {scale:.8g}")

        env = None
        gate = 10.0 ** (args.gate_db / 20.0)

        if args.engine == "playsound":
            if args.mode == "adaptive":
                block = max(1, round(args.rate * args.env_ms / 1000.0))
                env = compute_envelope(pcm, scale=scale, gain=args.gain, block=block)
            tile_len = max(1, round(args.rate * args.tile_ms / 1000.0))
            start_floor = 1
            tiles = start_floor + -(-sample_count // tile_len) + 1
            bpm = 60.0 * args.rate / tile_len
            title = args.title or f"{args.input.stem} [Sound Charting]"
            artist = args.artist or args.input.stem
            settings = make_settings(
                source=args.input,
                title=title,
                artist=artist,
                hitsound=args.hitsound,
                silence_name=silence.name,
                rate=args.rate,
                floors=tiles,
                initial_bpm=bpm,
                hitsound_volume=0,
                description=(
                    f"{args.rate} Hz PlaySound Sound Charting reconstruction, "
                    f"{tiles:,} straight tiles. Background audio is silent."
                ),
            )
            print(f"[3/4] Writing {tiles:,} tiles + PlaySound events ({args.mode})...")
            events, volume_sum = write_playsound_chart(
                output,
                pcm,
                settings,
                tiles=tiles,
                tile_len=tile_len,
                start_floor=start_floor,
                hitsound=args.hitsound,
                volume_max=args.volume_max,
                scale=scale,
                gain=args.gain,
                env=env,
                gate=gate,
                compact=args.compact_events,
                play_duration=args.play_duration,
            )
            del pcm
            print("[4/4] Creating silent background OGG...")
            install_silence(silence, duration + args.tile_ms / 1000.0 * (start_floor + 1), tmpdir)
            size = output.stat().st_size
            print()
            print(f"duration   : {duration:.3f} s")
            print(f"sample rate: {args.rate:,} Hz")
            print(f"tiles      : {tiles:,} (BPM {bpm:.10g})")
            print(f"PlaySound  : {events:,} ({events / duration:,.0f}/s, "
                  f"avg volume {volume_sum / max(events, 1):.1f})")
            if args.play_duration:
                print(f"voices     : ~{events / duration * args.play_duration / 1000:,.1f} "
                      f"concurrent (playDuration {args.play_duration} ms)")
            print(f"file size  : {size / 1e6:,.1f} MB")
            print(f"chart      : {output}")
            print(f"silence    : {silence}")
            return 0

        density_scale = 1.0
        if args.mode == "adaptive":
            block = max(1, round(args.rate * args.env_ms / 1000.0))
            env = compute_envelope(pcm, scale=scale, gain=args.gain, block=block)
            density_scale = args.max_density
            if args.max_tiles is not None and args.engine == "pdm":
                base = expected_pulses(
                    pcm, scale=scale, gain=args.gain, env=env, gate=gate
                )
                if base * density_scale > args.max_tiles:
                    density_scale = args.max_tiles / base
                    print(f"      --max-tiles: density scaled to {density_scale:.4g}")
                    if density_scale < 0.25 * args.max_density:
                        print(f"      WARNING: squeezing into {args.max_tiles:,} tiles keeps only "
                              f"{density_scale / args.max_density:.0%} of the pulses; the sound "
                              "will be mostly noise. Use --max-tiles 0 if your editor can "
                              "open bigger charts.")

        if args.engine == "tiles":
            vol_path = tmpdir / "vols.i16"
            print(f"[3/5] Encoding multi-level hits ({args.mode})...")
            floors = encode_multilevel_hits(
                pcm,
                hit_path,
                vol_path,
                volume_max=args.volume_max,
                scale=scale,
                gain=args.gain,
                env=env,
                gate=gate,
            )
        else:
            print(f"[3/5] Encoding 1-bit PDM pulses ({args.mode})...")
            floors = encode_pdm_hits(
                pcm,
                hit_path,
                scale=scale,
                gain=args.gain,
                env=env,
                gate=gate,
                density_scale=density_scale,
            )
        if floors == 0:
            raise SystemExit("PDM encoder produced no hits")
        del pcm

        if args.min_freq > 0 and floors:
            max_gap = int(args.rate / args.min_freq)
            kept = drop_isolated_hits(hit_path, vol_path, floors, max_gap)
            if kept < floors:
                print(f"      dropped {floors - kept:,} isolated pulses "
                      f"(> {max_gap:,} samples from both neighbours, < {args.min_freq:g} Hz)")
            floors = kept
            if floors == 0:
                raise SystemExit("No pulses left after --min-freq filtering")

        hits = np.memmap(hit_path, dtype="<i8", mode="r", shape=(floors,))
        volumes = (
            np.memmap(vol_path, dtype="<i2", mode="r", shape=(floors,))
            if vol_path is not None else None
        )
        initial_gap = max(1, int(hits[0]))
        initial_bpm = bpm_for_gap(args.rate, initial_gap)
        base_gap = None
        theta = mult = twirl = absolute = None
        path_writer = None
        speed_fn = None
        stream_lattice = (
            args.path == "lattice" and not args.trace
            and (args.steer_depth <= 0 or floors > STREAM_FLOORS or args.path_format == "pathdata")
        )
        if args.path_format == "pathdata" and args.path not in ("lattice", "straight"):
            raise SystemExit("--path-format pathdata needs --path lattice or straight")
        if args.path_format == "pathdata" and args.trace:
            raise SystemExit("--path-format pathdata cannot express Twirl traces; use angledata")
        if stream_lattice:
            ndirs = 6
            if args.steer_depth > 0:
                print(f"      steering skipped ({floors:,} floors; streaming writer)")
            top = max(1, 4096 * (ndirs - 1))
            hist = gap_histogram(hits, top)
            unit = args.lattice_unit or choose_lattice_unit(None, ndirs, hist=hist)
            qs = np.arange(1, ndirs) * unit
            natural = hist[qs[qs < len(hist) - 1]].sum() / max(1, hist.sum())
            print(f"      lattice unit: {unit} sample(s) = {360 // ndirs} deg "
                  f"({natural:.0%} of gaps turn without SetSpeed)")
            base_gap = float(ndirs // 2 * unit)
            initial_bpm = bpm_for_gap_f(args.rate, base_gap)
            base_bpm_l = 60.0 * args.rate / base_gap

            def speed_fn(gaps, _u=unit, _b=base_bpm_l):
                k0 = natural_turn(gaps, _u, 6)
                return np.where(k0 > 0, _b, _b * 3.0 * _u / np.maximum(gaps, 1))

            def path_writer(f, _u=unit):
                write_lattice_stream(f, hits, _u, 6, args.path_format)
        elif args.path == "straight" and args.path_format == "pathdata":
            def path_writer(f, _n=floors):
                for c in range(0, _n, PCM_CHUNK_SAMPLES):
                    f.write("R" * min(PCM_CHUNK_SAMPLES, _n - c))
        elif args.path == "lattice":
            ndirs = 4 if args.trace == "hilbert" else 6
            gaps_all = np.diff(np.asarray(hits, dtype=np.int64))
            unit = args.lattice_unit or choose_lattice_unit(gaps_all, ndirs)
            base_gap = float(ndirs // 2 * unit)  # one unit = 360/ndirs degrees
            initial_bpm = bpm_for_gap_f(args.rate, base_gap)
            natural = float((natural_turn(gaps_all, unit, ndirs) > 0).mean()) if len(gaps_all) else 0.0
            print(f"      lattice unit: {unit} sample(s) = {360 // ndirs} deg "
                  f"({natural:.0%} of gaps turn without SetSpeed)")
            k, mult = lattice_plan(gaps_all, unit)
            radius = shape_radius(floors, args.shape, args.fill)
            depth = args.steer_depth if args.steer_depth > 0 else 0
            if not args.trace:
                extra = f", Koch order {koch_order(radius)}" if args.shape == "koch" else ""
                print(f"      steering inside a {args.shape} "
                      f"(radius {radius:,.0f}{extra}, depth {depth})...")
            if args.trace:
                if args.curve_order is None and args.curve_segment is None:
                    order, seg = auto_curve_fit(args.trace, floors)
                else:
                    seg = max(1, args.curve_segment or 1)
                    order = args.curve_order or auto_curve_order(args.trace, floors, seg)
                lap, _ = curve_lap(args.trace, order, seg)
                print(f"      tracing {args.trace} order {order}: {len(lap):,} floors per lap, "
                      f"{floors / len(lap):.2f} laps")
                k, mult, twirl = trace_curve(gaps_all, lap, ndirs, unit)
            else:
                twirl = steer_lattice(k, depth, args.shape, radius)
            absolute = lattice_angles(k, twirl, ndirs)
            cells = lattice_cells(k, twirl, ndirs)
            key = cells[:, 0] * 4_294_967_296 + cells[:, 1]
            inside = in_shape(cells[:, 0], cells[:, 1], args.shape, radius).mean()
            where = "" if args.trace else f"inside shape: {inside:.1%}, "
            print(f"      overlapping floors: {1 - len(np.unique(key)) / len(key):.1%}, "
                  f"{where}Twirl: {int(twirl.sum()):,}")
        elif args.path == "angle":
            avg_gap = (
                (int(hits[-1]) - int(hits[0])) / (floors - 1) if floors > 1 else float(initial_gap)
            )
            # An average gap turns base_angle degrees, so one beat (180 deg)
            # lasts avg_gap * 180 / base_angle samples.
            base_gap = avg_gap * 180.0 / args.base_angle
            initial_bpm = bpm_for_gap_f(args.rate, base_gap)
            theta, mult = angle_path(np.diff(np.asarray(hits, dtype=np.int64)), base_gap)
            if args.steer_depth > 0 and len(theta):
                before = overlap_ratio(theta)
                print(f"      steering path (depth {args.steer_depth}, "
                      f"2^{args.steer_depth} futures per step)...")
                theta, mult = steer_angles(
                    theta, mult, args.steer_depth, spread=args.steer_spread
                )
                print(f"      overlapping floors: {before:.1%} -> {overlap_ratio(theta):.1%}")
        first_volume = int(volumes[0]) if volumes is not None else 100

        title = args.title or f"{args.input.stem} [Sound Charting]"
        artist = args.artist or args.input.stem
        settings = make_settings(
            source=args.input,
            title=title,
            artist=artist,
            hitsound=args.hitsound,
            silence_name=silence.name,
            rate=args.rate,
            floors=floors,
            initial_bpm=initial_bpm,
            hitsound_volume=first_volume,
            description=(
                f"{args.rate} Hz {'multi-level SetHitsound' if volumes is not None else '1-bit PDM'} "
                f"Sound Charting reconstruction, {floors:,} tiles ({args.path} path). "
                "Background audio is silent."
            ),
        )

        print(f"[4/5] Writing {floors:,} tiles ({args.path} path)...")
        speed_events, volume_events = write_chart(
            output, hits, settings, args.rate, volumes=volumes, hitsound=args.hitsound,
            base_gap=base_gap,
            theta=theta,
            mult=mult,
            twirl=twirl,
            absolute=absolute,
            path_writer=path_writer,
            path_format=args.path_format,
            speed_fn=speed_fn,
        )
        del hits, volumes

        print("[5/5] Creating silent background OGG...")
        install_silence(silence, duration, tmpdir)

    print()
    print(f"duration   : {duration:.3f} s")
    print(f"sample rate: {args.rate:,} Hz")
    print(f"tiles      : {floors:,} ({floors / duration:,.0f}/s)")
    print(f"SetSpeed   : {speed_events:,}")
    if args.engine == "tiles":
        print(f"SetHitsound: {volume_events:,}")
    print(f"file size  : {output.stat().st_size / 1e6:,.1f} MB")
    if base_gap is not None:
        detail = (f"avg gap = {args.base_angle:g} deg" if args.path == "angle"
                  else "lattice")
        print(f"base BPM   : {60 * args.rate / base_gap:,.3f} "
              f"(1 beat = {base_gap:.4f} samples, {detail})")
    else:
        print(f"max BPM    : {60 * args.rate:,.0f}")
    print(f"chart      : {output}")
    print(f"silence    : {silence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
