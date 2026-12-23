"""Shared IONEX fixture writer (Task 2; reused by the GimStore tests)."""
import gzip
from pathlib import Path


def make_ionex(tmp, exponent=-1, value=200, issued="23-DEC-26 07:23",
               start=(2026, 12, 23, 0, 0, 0), n_maps=3, interval_s=3600,
               values=None):
    """Write a gzipped IONEX file under ``tmp`` and return its path.

    3 hourly maps on a 5°×5° grid (lat 90..-90, lon -180..180), constant
    integer ``value`` per map unless ``values`` (one int per map) is given.
    The stored integer is ``value``; the TECU it means is value*10**exponent.
    """
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    values = list(values) if values is not None else [value] * n_maps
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
        sec = h * 3600 + mi * 60 + s + k * interval_s
        eh, em, es = sec // 3600 % 24, sec // 60 % 60, sec % 60
        out.append(f"{k + 1:6d}                                                      START OF TEC MAP")
        out.append(f"  {y:4d}  {mo:4d}  {d:4d}  {eh:4d}  {em:4d}  {es:4d}                        EPOCH OF CURRENT MAP")
        for lat in range(90, -95, -5):
            out.append(f"  {lat:6.1f}-180.0 180.0   5.0 450.0                        LAT/LON1/LON2/DLON/H")
            row = ("%5d" % v) * 16
            out += [row] * 4 + [("%5d" % v) * 9]   # 73 values
        out.append(f"{k + 1:6d}                                                      END OF TEC MAP")
    p = tmp / "fixture_GIM.INX.gz"
    with gzip.open(p, "wt") as f:
        f.write("\n".join(out) + "\n")
    return p
