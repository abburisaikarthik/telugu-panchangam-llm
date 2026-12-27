"""Astronomy layer: thin wrappers around Swiss Ephemeris.

Everything here works in Julian Days (UT). Conversions to local time happen
in the presentation layer, so the maths never has to think about time zones.

Conventions used (same as most published Telugu panchangams):
  * Sidereal zodiac with the Lahiri (Chitrapaksha) ayanamsa.
  * Sunrise/sunset = upper limb of the Sun touching the horizon, with
    standard atmospheric refraction (Swiss Ephemeris default).
  * Moshier ephemeris (built into the library, no data files needed).
    Its accuracy, well under an arcsecond for the Sun and a few arcseconds
    for the Moon, moves event times by seconds, which is far below the
    minute-level precision panchangams are published at.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Callable

import swisseph as swe

# Swiss Ephemeris keeps its settings per thread: the ayanamsa set here, at
# import, applies only to the importing thread. Every other thread (say, a
# web server's request thread) would silently get the library default, not
# Lahiri, and wrong nakshatra and yoga times. So each thread sets it before
# its first sidereal calculation (_sidereal).
swe.set_sid_mode(swe.SIDM_LAHIRI)
_thread = threading.local()


def _sidereal() -> None:
    if not getattr(_thread, "lahiri", False):
        swe.set_sid_mode(swe.SIDM_LAHIRI)
        _thread.lahiri = True

_FLAGS = swe.FLG_MOSEPH | swe.FLG_SIDEREAL | swe.FLG_SPEED
_FLAGS_TROPICAL = swe.FLG_MOSEPH | swe.FLG_SPEED


# --------------------------------------------------------------------------
# Time conversions
# --------------------------------------------------------------------------

def datetime_to_jd(dt: datetime) -> float:
    """Timezone-aware datetime -> Julian Day (UT)."""
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    u = dt.astimezone(timezone.utc)
    hour = u.hour + u.minute / 60 + (u.second + u.microsecond / 1e6) / 3600
    return swe.julday(u.year, u.month, u.day, hour, swe.GREG_CAL)


def jd_to_datetime(jd: float, tz: timezone) -> datetime:
    """Julian Day (UT) -> timezone-aware datetime, rounded to the second."""
    y, m, d, h = swe.revjul(jd, swe.GREG_CAL)
    base = datetime(y, m, d, tzinfo=timezone.utc)
    dt = base + timedelta(seconds=round(h * 3600))
    return dt.astimezone(tz)


# --------------------------------------------------------------------------
# Positions
# --------------------------------------------------------------------------

def sun_longitude(jd: float) -> float:
    """Sidereal (Lahiri) ecliptic longitude of the Sun, degrees 0..360."""
    _sidereal()
    return swe.calc_ut(jd, swe.SUN, _FLAGS)[0][0] % 360.0


def moon_longitude(jd: float) -> float:
    """Sidereal (Lahiri) ecliptic longitude of the Moon, degrees 0..360."""
    _sidereal()
    return swe.calc_ut(jd, swe.MOON, _FLAGS)[0][0] % 360.0


def elongation(jd: float) -> float:
    """Moon minus Sun, degrees 0..360. Drives tithi and karana.

    The ayanamsa cancels out in the difference, so this is the same in the
    sidereal and tropical zodiacs.
    """
    return (moon_longitude(jd) - sun_longitude(jd)) % 360.0


def sun_plus_moon(jd: float) -> float:
    """Sidereal Sun + Moon, degrees 0..360. Drives the yoga."""
    return (sun_longitude(jd) + moon_longitude(jd)) % 360.0


def ayanamsa(jd: float) -> float:
    _sidereal()
    return swe.get_ayanamsa_ut(jd)


# --------------------------------------------------------------------------
# Rise and set
# --------------------------------------------------------------------------

def _rise_set(jd_start: float, lat: float, lon: float, alt: float, flag: int) -> float:
    res, tret = swe.rise_trans(jd_start, swe.SUN, flag, (lon, lat, alt),
                               0.0, 0.0, swe.FLG_MOSEPH)
    if res != 0:
        raise ValueError("Sun does not rise/set at this latitude on this date")
    return tret[0]


def next_sunrise(jd_start: float, lat: float, lon: float, alt: float = 0.0) -> float:
    return _rise_set(jd_start, lat, lon, alt, swe.CALC_RISE)


def next_sunset(jd_start: float, lat: float, lon: float, alt: float = 0.0) -> float:
    return _rise_set(jd_start, lat, lon, alt, swe.CALC_SET)


# --------------------------------------------------------------------------
# Finding when an angle crosses a boundary
# --------------------------------------------------------------------------

def _signed_diff(a: float, b: float) -> float:
    """a - b mapped into (-180, 180]."""
    d = (a - b) % 360.0
    return d - 360.0 if d > 180.0 else d


def find_crossing(angle_fn: Callable[[float], float], target: float,
                  jd_from: float, step: float = 0.1, max_days: float = 40.0,
                  tol_days: float = 1.0 / 86400) -> float:
    """First Julian Day after `jd_from` at which a steadily *increasing* angle
    (elongation, Moon longitude, Sun+Moon, ...) reaches `target` degrees.

    Walks forward in `step`-day hops until the sign of (angle - target)
    flips from negative to positive, then bisects to `tol_days` (1 second).
    """
    lo = jd_from
    d_lo = _signed_diff(angle_fn(lo), target)
    jd = lo
    while jd - jd_from < max_days:
        hi = jd + step
        d_hi = _signed_diff(angle_fn(hi), target)
        if d_lo < 0 <= d_hi and d_hi - d_lo < 90:
            lo = jd
            while hi - lo > tol_days:
                mid = (lo + hi) / 2
                if _signed_diff(angle_fn(mid), target) < 0:
                    lo = mid
                else:
                    hi = mid
            return hi
        jd, d_lo = hi, d_hi
    raise RuntimeError(f"angle did not reach {target} deg within {max_days} days")


def find_previous_crossing(angle_fn: Callable[[float], float], target: float,
                           jd_before: float, search_back: float = 35.0) -> float:
    """Most recent Julian Day at or before `jd_before` when the angle reached
    `target`. Searches forward from `jd_before - search_back` and keeps the
    last hit, which is simple and robust.

    A hit up to 1 second after `jd_before` still counts: find_crossing only
    pins a crossing down to 1 second, so a boundary crossed a fraction of a
    second before `jd_before` can come back as just after it (this happened
    for the nakshatra on 2027-02-10 in Hyderabad)."""
    tol = 1.0 / 86400
    jd = jd_before - search_back
    last = None
    while True:
        try:
            hit = find_crossing(angle_fn, target, jd, max_days=jd_before - jd + tol)
        except RuntimeError:
            break
        if hit > jd_before + tol:
            break
        last = hit
        jd = hit + 1e-4
    if last is None:
        raise RuntimeError("no previous crossing found")
    return last
