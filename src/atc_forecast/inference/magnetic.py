"""Magnetic declination, to read ATC headings against ADS-B track.

Controllers assign magnetic headings ("turn left heading two seven zero"); ADS-B reports
true track. The difference is the declination D (east positive): true = magnetic + D. It is
about -14 deg at Boston and +13 deg at San Francisco, enough to turn a 20 deg heading change
into a 6 deg or a 34 deg one. The synthetic labels come from the true exit track, so the
offset applies to recorded speech only.

D comes from the World Magnetic Model 2025 (pygeomag), valid 2025-2030.
"""

from datetime import datetime, timezone
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _model():
    from pygeomag import GeoMag
    return GeoMag(coefficients_file="wmm/WMM_2025.COF")


def decimal_year(t_unix: float) -> float:
    d = datetime.fromtimestamp(float(t_unix), tz=timezone.utc)
    start = datetime(d.year, 1, 1, tzinfo=timezone.utc)
    end = datetime(d.year + 1, 1, 1, tzinfo=timezone.utc)
    return d.year + (d - start).total_seconds() / (end - start).total_seconds()


@lru_cache(maxsize=65536)
def _decl(lat_q: float, lon_q: float, year_q: float) -> float:
    return float(_model().calculate(glat=lat_q, glon=lon_q, alt=0.0, time=year_q).d)


def declination(lat, lon, t_unix) -> np.ndarray:
    """Declination in degrees (east positive) at each (lat, lon, time). Positions are rounded
    to 0.1 deg and time to 0.01 year: the field changes far less than a degree over either."""
    lat, lon, t = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float),
                                      np.asarray(t_unix, float))
    out = np.empty(lat.shape, np.float32)
    for i, (a, o, s) in enumerate(zip(lat.ravel(), lon.ravel(), t.ravel())):
        out.flat[i] = _decl(round(a, 1), round(o, 1), round(decimal_year(s), 2))
    return out
