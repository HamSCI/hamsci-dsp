"""
IONEX parser — reads IGS Global Ionosphere Map (GIM) files.

Canonical home of IONEXParser since the hf-timestd split (design §5.2);
moved verbatim from ``hf_timestd.core.ionex_parser`` (itself the P-H18
consolidation of the old ``scripts/ionex_integration.py`` exec-loading).
hf-timestd re-exports from here during the shim era.

IONEX files contain global VTEC maps on a lat/lon grid at a 2-hour cadence
(12 maps per day); VTEC is in TECU (10^16 electrons/m^2).
"""

import gzip
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class IONEXParser:
    """
    Parser for IONEX format files.

    IONEX files contain global TEC maps at 2-hour intervals.
    """

    def __init__(self, ionex_file: Path):
        """
        Initialize parser with IONEX file.

        Args:
            ionex_file: Path to IONEX file (.YYi or .YYi.Z)
        """
        self.ionex_file = Path(ionex_file)
        self.maps = []  # List of (epoch, lat_grid, lon_grid, tec_grid); epochs UTC-aware, TEC in TECU, NaN = no value
        self.epochs: List[datetime] = []
        self.interval_s: int = 0
        self.issued: Optional[datetime] = None
        self.exponent: int = -1
        self._parse()

    def _parse(self):
        """Parse IONEX file and extract TEC maps."""
        # Handle compressed files
        if str(self.ionex_file).endswith('.gz'):
            # Modern format: gzip compression
            try:
                with gzip.open(self.ionex_file, 'rt') as f:
                    lines = f.readlines()
            except Exception as e:
                logger.error(f"Failed to decompress .gz file: {e}")
                raise
        elif str(self.ionex_file).endswith('.Z'):
            # Legacy format: Unix compress (.Z)
            import subprocess
            decompressed = str(self.ionex_file)[:-2]  # Remove .Z
            try:
                # Try uncompress command first
                subprocess.run(['uncompress', '-c', str(self.ionex_file)],
                              stdout=open(decompressed, 'w'), check=True, stderr=subprocess.PIPE)
            except (FileNotFoundError, subprocess.CalledProcessError):
                try:
                    # Fallback to gunzip (some systems use this for .Z)
                    subprocess.run(['gunzip', '-d', '-c', str(self.ionex_file)],
                                  stdout=open(decompressed, 'w'), check=True, stderr=subprocess.PIPE)
                except Exception as e:
                    logger.error(f"Failed to decompress .Z file: {e}")
                    raise
            with open(decompressed, 'r') as f:
                lines = f.readlines()
        else:
            # Uncompressed file
            with open(self.ionex_file, 'r') as f:
                lines = f.readlines()

        # Parse header
        # IONEX format uses fixed columns: data in columns 1-60, label in 61-80
        lat_min, lat_max, lat_step = None, None, None
        lon_min, lon_max, lon_step = None, None, None

        for line in lines:
            if 'END OF HEADER' in line:
                break
            if 'PGM / RUN BY / DATE' in line:
                m = re.search(r'(\d{2}-[A-Za-z]{3}-\d{2})\s+(\d{2}:\d{2})', line[:60])
                if m:
                    try:
                        self.issued = datetime.strptime(
                            f"{m.group(1).title()} {m.group(2)}", "%d-%b-%y %H:%M"
                        ).replace(tzinfo=timezone.utc)
                    except ValueError:
                        logger.warning(f"Unparseable issue time: {line.strip()}")
            elif 'EXPONENT' in line:
                try:
                    self.exponent = int(line[:60].split()[0])
                except (ValueError, IndexError):
                    logger.warning(f"Unparseable EXPONENT: {line.strip()}")
            elif line[60:].strip() == 'INTERVAL':
                try:
                    self.interval_s = int(float(line[:60].split()[0]))
                except (ValueError, IndexError):
                    logger.warning(f"Unparseable INTERVAL: {line.strip()}")
            elif 'LAT1 / LAT2 / DLAT' in line:
                try:
                    # Extract first 60 characters (data section)
                    data_section = line[:60].strip()
                    values = data_section.split()
                    if len(values) >= 3:
                        lat_min = float(values[0])
                        lat_max = float(values[1])
                        lat_step = float(values[2])
                except Exception as e:
                    logger.warning(f"Failed to parse LAT line: {line.strip()} - {e}")
                    continue

            elif 'LON1 / LON2 / DLON' in line:
                try:
                    data_section = line[:60].strip()
                    values = data_section.split()
                    if len(values) >= 3:
                        lon_min = float(values[0])
                        lon_max = float(values[1])
                        lon_step = float(values[2])
                except Exception as e:
                    logger.warning(f"Failed to parse LON line: {line.strip()} - {e}")
                    continue


        if lat_min is None or lon_min is None:
            raise ValueError(f"Failed to parse IONEX header - lat_min={lat_min}, lon_min={lon_min}")

        # Create grids
        lat_grid = np.arange(lat_min, lat_max + lat_step/2, lat_step)
        lon_grid = np.arange(lon_min, lon_max + lon_step/2, lon_step)
        # Files list latitudes north to south (negative DLAT); keep the grid
        # ascending so searchsorted/interpolation work.  Rows are placed by
        # nearest-latitude lookup, so the map stays consistent.
        if lat_grid[0] > lat_grid[-1]:
            lat_grid = lat_grid[::-1].copy()
        scale = 10.0 ** self.exponent

        # Parse TEC maps
        current_map = None
        current_epoch = None
        lat_idx = 0

        for line in lines:
            if 'START OF TEC MAP' in line:
                # New map
                current_map = np.full((len(lat_grid), len(lon_grid)), np.nan)
                lat_idx = 0
            elif 'EPOCH OF CURRENT MAP' in line:
                # Extract epoch timestamp
                parts = line.split()
                year, month, day, hour, minute, second = map(int, parts[:6])
                current_epoch = datetime(year, month, day, hour, minute, second,
                                         tzinfo=timezone.utc)
            elif 'LAT/LON1/LON2/DLON/H' in line:
                # TEC data for this latitude
                # Format: LAT LON1 LON2 DLON H (but LAT and LON1 may be concatenated like "87.5-180.0")
                try:
                    data_section = line[:60].strip()
                    # Handle case where lat and lon1 are concatenated (e.g., "87.5-180.0")
                    # Split on whitespace first
                    parts = data_section.split()
                    if len(parts) >= 1:
                        # First part might be "87.5-180.0" or just "87.5"
                        first_part = parts[0]
                        # Check if it contains a negative sign after the first character
                        if '-' in first_part[1:]:  # Skip first char in case lat is negative
                            # Split on the second occurrence of '-'
                            split_idx = first_part.index('-', 1)
                            lat_value = float(first_part[:split_idx])
                        else:
                            lat_value = float(first_part)

                        # Find latitude index
                        lat_idx = np.argmin(np.abs(lat_grid - lat_value))
                        # Longitude fill position for the data lines that
                        # follow.  BUG FIX (found by the split's new parse
                        # tests, 2026-08-24): this was a per-line local
                        # reset to 0, so of the 5 continuation lines per
                        # latitude (73 lons, 16 values/line) only the
                        # first 16 columns were ever filled — IONEX VTEC
                        # read ~0 over most of the globe.
                        lon_fill = 0
                except Exception as e:
                    logger.debug(f"Failed to parse LAT/LON line: {line.strip()} - {e}")
                    continue
            elif 'END OF TEC MAP' in line:
                # Save completed map
                if current_map is not None and current_epoch is not None:
                    self.maps.append((current_epoch, lat_grid, lon_grid, current_map.copy()))
            elif current_map is not None and line.strip():
                # TEC values - only parse if line contains numeric data
                # Skip lines with keywords
                if any(keyword in line for keyword in ['START', 'EPOCH', 'LAT/LON', 'END', 'COMMENT']):
                    continue
                try:
                    values = [int(v) for v in line.split()]
                    # TECU = integer * 10**EXPONENT; 9999 means no value.
                    raw = np.array(values)
                    tec_values = np.where(raw == 9999, np.nan, raw * scale)
                    # Fill longitude values for this latitude, continuing
                    # from where the previous continuation line stopped.
                    for i, val in enumerate(tec_values):
                        if lon_fill + i < len(lon_grid):
                            current_map[lat_idx, lon_fill + i] = val
                    lon_fill += len(tec_values)
                except (ValueError, IndexError):
                    # Skip lines that don't contain valid TEC data
                    continue

        self.epochs = [m[0] for m in self.maps]
        if not self.interval_s and len(self.epochs) > 1:
            self.interval_s = int((self.epochs[1] - self.epochs[0]).total_seconds())
        logger.info(f"Parsed {len(self.maps)} TEC maps from {self.ionex_file}")

    @staticmethod
    def _utc(t: datetime) -> datetime:
        """Naive datetimes are taken as UTC."""
        return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)

    def covers(self, t: datetime) -> bool:
        """True iff the file's first epoch <= t <= its last epoch."""
        if not self.epochs:
            return False
        return self.epochs[0] <= self._utc(t) <= self.epochs[-1]

    def map_at(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(lat_grid, lon_grid, tec) of map i in TECU; no-value cells are NaN."""
        _, lat_grid, lon_grid, tec = self.maps[i]
        return lat_grid, lon_grid, tec

    def value_at(self, i: int, lat: float, lon: float) -> Optional[float]:
        """Bilinear VTEC (TECU) from map i alone.

        Longitude is wrapped into the grid's own range, so -179.9, 180.0,
        180.1 and -180.0 all work on a -180..180 grid.  Latitude beyond the
        grid is held at the edge.  Returns None if any of the four corners
        is NaN (IONEX 9999).
        """
        _, lat_grid, lon_grid, tec = self.maps[i]
        lon0 = float(lon_grid[0])
        lon = lon0 + (lon - lon0) % 360.0
        lat = min(max(lat, float(lat_grid[0])), float(lat_grid[-1]))
        v = self._bilinear_interpolate(lat, lon, lat_grid, lon_grid, tec)
        return None if np.isnan(v) else float(v)

    def interpolate(self, lat: float, lon: float, timestamp: datetime) -> Optional[float]:
        """
        Interpolate VTEC at specific location and time.

        Args:
            lat: Latitude (degrees, -90 to 90)
            lon: Longitude (degrees, any; wrapped into the grid's range)
            timestamp: UTC timestamp (naive is taken as UTC)

        Returns:
            VTEC in TECU, or None if the time lies outside the file's span
            or a needed grid corner has no value.
        """
        if not self.maps or not self.covers(timestamp):
            return None
        t = self._utc(timestamp)

        before_idx = max(i for i, e in enumerate(self.epochs) if e <= t)
        after_idx = min(i for i, e in enumerate(self.epochs) if e >= t)

        if before_idx == after_idx:
            return self.value_at(before_idx, lat, lon)

        v0 = self.value_at(before_idx, lat, lon)
        v1 = self.value_at(after_idx, lat, lon)
        if v0 is None or v1 is None:
            return None
        dt_total = (self.epochs[after_idx] - self.epochs[before_idx]).total_seconds()
        weight = (t - self.epochs[before_idx]).total_seconds() / dt_total if dt_total > 0 else 0
        return v0 * (1 - weight) + v1 * weight

    def _bilinear_interpolate(
        self, lat: float, lon: float,
        lat_grid: np.ndarray, lon_grid: np.ndarray, tec_map: np.ndarray
    ) -> float:
        """Bilinear interpolation on 2D grid."""
        # Find surrounding grid points
        lat_idx = np.searchsorted(lat_grid, lat)
        lon_idx = np.searchsorted(lon_grid, lon)

        # Clamp to grid bounds
        lat_idx = max(1, min(lat_idx, len(lat_grid) - 1))
        lon_idx = max(1, min(lon_idx, len(lon_grid) - 1))

        # Get surrounding points
        lat0, lat1 = lat_grid[lat_idx - 1], lat_grid[lat_idx]
        lon0, lon1 = lon_grid[lon_idx - 1], lon_grid[lon_idx]

        # Get TEC values at corners
        tec00 = tec_map[lat_idx - 1, lon_idx - 1]
        tec01 = tec_map[lat_idx - 1, lon_idx]
        tec10 = tec_map[lat_idx, lon_idx - 1]
        tec11 = tec_map[lat_idx, lon_idx]

        # Bilinear interpolation
        lat_weight = (lat - lat0) / (lat1 - lat0) if lat1 != lat0 else 0
        lon_weight = (lon - lon0) / (lon1 - lon0) if lon1 != lon0 else 0

        tec_bottom = tec00 * (1 - lon_weight) + tec01 * lon_weight
        tec_top = tec10 * (1 - lon_weight) + tec11 * lon_weight

        vtec = tec_bottom * (1 - lat_weight) + tec_top * lat_weight

        return vtec
