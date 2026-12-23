"""Shared IONEX fixture writer (Task 2; reused by the GimStore tests)."""
import gzip
import math
from datetime import datetime, timedelta
from pathlib import Path


def make_ionex(tmp, exponent=-1, value=200, issued="23-DEC-26 07:23",
               start=(2026, 12, 23, 0, 0, 0), n_maps=3, interval_s=3600,
               values=None, name="fixture_GIM.INX.gz", grid_fn=None):
    """Write a gzipped IONEX file under ``tmp`` and return its path.

    3 hourly maps on a 5°×5° grid (lat 90..-90, lon -180..180), constant
    integer ``value`` per map unless ``values`` (one int per map) is given.
    The stored integer is ``value``; the TECU it means is value*10**exponent.
    ``grid_fn(k, lat, lon) -> int`` (map index, degrees) overrides the constant;
    then ``n_maps`` sets the map count.  ``name`` is the file name.
    """
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    values = list(values) if values is not None else [value] * n_maps
    if grid_fn is not None:
        values = [None] * n_maps
    y, mo, d, h, mi, s = start
    out = [
        "     1.0            IONOSPHERE MAPS     GPS                 IONEX VERSION / TYPE",
        f"IONINX V5.5         AIUB                {issued:<20}PGM / RUN BY / DATE",
        f"  {y:4d}  {mo:4d}  {d:4d}  {h:4d}  {mi:4d}  {s:4d}                        EPOCH OF FIRST MAP",
        f"  {interval_s:4d}                                                      INTERVAL",
        f"  {len(values):4d}                                                      # OF MAPS IN FILE",
        f"  {exponent:4d}                                                      EXPONENT",
        "    90.0 -90.0  -5.0                                        LAT1 / LAT2 / DLAT",
        "  -180.0 180.0   5.0                                        LON1 / LON2 / DLON",
        "                                                            END OF HEADER",
    ]
    for k, v in enumerate(values):
        ep = datetime(y, mo, d, h, mi, s) + timedelta(seconds=k * interval_s)
        ey, emo, ed, eh, em, es = ep.year, ep.month, ep.day, ep.hour, ep.minute, ep.second
        out.append(f"{k + 1:6d}                                                      START OF TEC MAP")
        out.append(f"  {ey:4d}  {emo:4d}  {ed:4d}  {eh:4d}  {em:4d}  {es:4d}                        EPOCH OF CURRENT MAP")
        for lat in range(90, -95, -5):
            out.append(f"  {lat:6.1f}-180.0 180.0   5.0 450.0                        LAT/LON1/LON2/DLON/H")
            vals = [int(grid_fn(k, lat, -180 + 5 * j)) if grid_fn else v for j in range(73)]
            for a in range(0, 73, 16):
                out.append("".join("%5d" % x for x in vals[a:a + 16]))
        out.append(f"{k + 1:6d}                                                      END OF TEC MAP")
    p = tmp / name
    with gzip.open(p, "wt") as f:
        f.write("\n".join(out) + "\n")
    return p


BULGE_PEAK = 80.0   # TECU


def write_day(tmp, prefix, day, value=200, issued="23-DEC-26 07:23", year=2026,
              interval_s=3600, **kw):
    """One IGS/CODE-named day file: maps at 00:00 .. 24:00 inclusive (25 hourly)."""
    start = datetime(year, 1, 1) + timedelta(days=day - 1)
    step = "01H" if interval_s == 3600 else "02H"
    name = f"{prefix}_{year}{day:03d}0000_01D_{step}_GIM.INX.gz"
    n = 24 * 3600 // interval_s + 1
    return make_ionex(tmp, value=value, issued=issued, n_maps=n, interval_s=interval_s,
                      start=(start.year, start.month, start.day, 0, 0, 0), name=name, **kw)


def write_bulge_day(tmp, prefix, day, **kw):
    """Gaussian bulge (sigma 15 deg, 80 TECU) whose peak sits at lon = 15*(12-UT)."""
    def bulge(k, lat, lon):
        d = (lon - 15.0 * (12 - k) + 180.0) % 360.0 - 180.0
        return round(BULGE_PEAK * 10 * math.exp(-(d / 15.0) ** 2))
    return write_day(tmp, prefix, day, grid_fn=bulge, **kw)
