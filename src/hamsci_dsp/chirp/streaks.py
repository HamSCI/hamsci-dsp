"""Per-bin background and dashes for the chirp scout's waterfall.

A radiod spectrum frame gives power in dB per bin.  ``BinBackground`` keeps
a slow per-bin average so steady carriers drop out of the excess.
``frame_dashes`` turns one frame's excess into short runs of bright bins
("dashes"): at a few frames a second, a chirp sweep shows as one dash per
frame, and a later stage fits lines through them.

Pure functions and numpy.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOLD_DB = 6.0
MAD_FLOOR_DB = 0.5


class BinBackground:
    """Exponential average in dB for each bin, with a hold on bright bins.

    The first frame seeds the background.  A bin whose excess exceeds
    ``hold_db`` updates at one tenth the rate, so a sweep passing through
    does not lift the floor.
    """

    def __init__(self, n_bins: int, tau_frames: float = 150.0, hold_db: float = HOLD_DB):
        self.n_bins = n_bins
        self.alpha = 1.0 / tau_frames
        self.hold_db = hold_db
        self.background: np.ndarray | None = None

    def update(self, power_db: np.ndarray) -> np.ndarray:
        """Return the frame's excess over the background, then fold it in."""
        p = np.asarray(power_db, dtype=float)
        if p.shape != (self.n_bins,):
            raise ValueError(f"power_db must have shape ({self.n_bins},)")
        if self.background is None:
            self.background = p.copy()
            return np.zeros(self.n_bins)
        excess = p - self.background
        alpha = np.where(excess > self.hold_db, self.alpha / 10.0, self.alpha)
        self.background += alpha * excess
        return excess


@dataclass(frozen=True)
class Dash:
    """A run of bright adjacent bins in one frame."""
    t_s: float
    f_lo_hz: float
    f_hi_hz: float
    peak_db: float

    @property
    def f_hz(self) -> float:
        return 0.5 * (self.f_lo_hz + self.f_hi_hz)


def frame_dashes(excess_db, *, f0_hz: float, bin_hz: float, t_s: float,
                 k_mad: float = 6.0, min_bins: int = 2,
                 max_dashes: int = 200) -> tuple[list[Dash], float, bool]:
    """Find dashes in one frame's excess; return (dashes, median_excess_db, burst).

    A bin passes when its excess exceeds ``k_mad`` times the frame's median
    absolute excess (floored at 0.5 dB).  A dash is a maximal run of at
    least ``min_bins`` passing bins.  More than ``max_dashes`` runs mark a
    burst (lightning, switching noise): the frame yields no dashes.
    """
    ex = np.asarray(excess_db, dtype=float)
    median = float(np.median(ex))
    threshold = k_mad * max(float(np.median(np.abs(ex))), MAD_FLOOR_DB)
    passing = np.concatenate(([False], ex > threshold, [False]))
    edges = np.flatnonzero(np.diff(passing.astype(np.int8)))
    runs = [(a, b - 1) for a, b in zip(edges[0::2], edges[1::2]) if b - a >= min_bins]
    if len(runs) > max_dashes:
        return [], median, True
    dashes = [Dash(t_s=t_s, f_lo_hz=f0_hz + a * bin_hz, f_hi_hz=f0_hz + b * bin_hz,
                   peak_db=float(ex[a:b + 1].max())) for a, b in runs]
    return dashes, median, False
