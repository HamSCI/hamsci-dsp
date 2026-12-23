"""GimStore: the right global ionosphere map, rotated in time, honest about itself.

Reads a folder of IONEX files (no network).  For a point and a time it picks
the best-ranked file that covers the time and has a value there, interpolates
between the two bracketing maps along the sun's apparent motion (IONEX 1.0),
and reports the product, its kind, the forecast age and a sigma.
"""
import logging
import os
import re
import threading
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .ionex import IONEXParser

logger = logging.getLogger(__name__)

RANK = ("IGS0OPSFIN", "IGS0OPSRAP", "COD0OPSRAP", "COD0OPSP0D", "COD0OPSP1D")
SIGMA_TECU = {"final": 2.0, "rapid": 3.0, "forecast": 5.0}
FORECAST_SIGMA_PER_H = 0.1

_KIND = {
    "IGS0OPSFIN": "final",
    "IGS0OPSRAP": "rapid",
    "COD0OPSRAP": "rapid",
    "COD0OPSP0D": "forecast",
    "COD0OPSP1D": "forecast",
}
_NAME_RE = re.compile(
    r"^(?P<prefix>" + "|".join(RANK) + r")_(?P<year>\d{4})(?P<doy>\d{3})0000_01D_(?:01H|02H)_GIM\.INX\.gz$"
)
_CACHE_SIZE = 8


@dataclass(frozen=True)
class GimValue:
    vtec_tecu: float
    sigma_tecu: float
    product: str                # e.g. "COD0OPSP0D"
    kind: str                   # "final" | "rapid" | "forecast"
    map_epoch: datetime         # the earlier of the two maps blended
    age_h: Optional[float]      # forecasts only
    file: Path


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


class GimStore:
    def __init__(self, ionex_dir: Optional[Path], max_age_h: float = 48.0):
        self.dir = Path(ionex_dir) if ionex_dir is not None else None
        self.max_age_h = max_age_h
        self._lock = threading.Lock()   # guards listing, parse cache and bad set
        self._listing_mtime: Optional[int] = None
        # (rank index, day start UTC, path), best rank first, newest day first
        self._files: List[Tuple[int, datetime, Path]] = []
        self._cache: "OrderedDict[Tuple[Path, int], IONEXParser]" = OrderedDict()
        self._bad: Set[Tuple[Path, int]] = set()

    # -- folder ---------------------------------------------------------
    def _list(self) -> List[Tuple[int, datetime, Path]]:
        try:
            mt = os.stat(self.dir).st_mtime_ns
        except OSError:
            self._listing_mtime, self._files = None, []
            return self._files
        if mt == self._listing_mtime:
            return self._files
        files = []
        for p in self.dir.iterdir():
            m = _NAME_RE.match(p.name)
            if not m:
                continue
            day = datetime(int(m["year"]), 1, 1, tzinfo=timezone.utc) + timedelta(days=int(m["doy"]) - 1)
            files.append((RANK.index(m["prefix"]), day, p))
        files.sort(key=lambda f: (f[0], -f[1].timestamp()))
        self._listing_mtime, self._files = mt, files
        return files

    def _parser(self, path: Path) -> Optional[IONEXParser]:
        try:
            key = (path, os.stat(path).st_mtime_ns)
        except OSError:
            return None
        if key in self._bad:
            return None
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        try:
            parser = IONEXParser(path)
            if not parser.epochs:
                raise ValueError("no maps")
        except Exception as e:
            self._bad.add(key)
            logger.warning("GimStore: skipping unreadable IONEX file %s: %s", path, e)
            return None
        self._cache[key] = parser
        while len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return parser

    # -- lookup ---------------------------------------------------------
    def vtec(self, lat: float, lon: float, t: datetime) -> Optional[GimValue]:
        """Best-ranked covering GIM value at (lat, lon, t); a naive ``t`` is treated as UTC.

        Thread-safe: one lock covers the whole lookup.
        """
        if self.dir is None:
            return None
        with self._lock:
            return self._vtec(lat, lon, t)

    def _vtec(self, lat: float, lon: float, t: datetime) -> Optional[GimValue]:
        t = _utc(t)
        for rank, day, path in self._list():
            if not (day <= t <= day + timedelta(days=1)):
                continue
            prefix = RANK[rank]
            kind = _KIND[prefix]
            parser = self._parser(path)
            if parser is None or not parser.covers(t):
                continue
            age_h = None
            if kind == "forecast":
                if parser.issued is None:
                    continue
                age_h = max(0.0, (t - _utc(parser.issued)).total_seconds() / 3600.0)
                if age_h > self.max_age_h:
                    continue
            hit = self._rotated(parser, lat, lon, t)
            if hit is None:
                continue
            value, map_epoch = hit
            sigma = SIGMA_TECU[kind] + (FORECAST_SIGMA_PER_H * age_h if age_h is not None else 0.0)
            return GimValue(value, sigma, prefix, kind, map_epoch, age_h, path)
        return None

    @staticmethod
    def _rotated(parser: IONEXParser, lat: float, lon: float,
                 t: datetime) -> Optional[Tuple[float, datetime]]:
        """IONEX 1.0 time interpolation with longitude rotation."""
        ep = parser.epochs
        i = bisect_right(ep, t) - 1          # ep[i] <= t
        if i < 0:
            return None
        if ep[i] == t or i + 1 >= len(ep):
            v = parser.value_at(i, lat, lon)
            return None if v is None else (v, ep[i])
        t0, t1 = ep[i], ep[i + 1]
        v0 = parser.value_at(i, lat, lon + 15.0 * (t - t0).total_seconds() / 3600.0)
        v1 = parser.value_at(i + 1, lat, lon - 15.0 * (t1 - t).total_seconds() / 3600.0)
        if v0 is None or v1 is None:
            return None
        w = (t - t0).total_seconds() / (t1 - t0).total_seconds()
        return (1.0 - w) * v0 + w * v1, t0
