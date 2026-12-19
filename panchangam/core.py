"""The Panchangam for one day at one place.

A Hindu day runs from sunrise to the next sunrise. The element "of the day"
(the tithi, nakshatra and so on) is the one in force at sunrise, but an
element often ends partway through the day, so every element is returned as
a list of spans with start and end times covering sunrise to next sunrise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Callable

import swisseph as swe

from . import astro, names
from .cities import DEFAULT_CITY, Place, get_place
from .muhurta import TimeWindow, day_timings

TITHI_DEG = 12.0
KARANA_DEG = 6.0
NAKSHATRA_DEG = 360.0 / 27
YOGA_DEG = 360.0 / 27
RASHI_DEG = 30.0


@dataclass
class Span:
    """One element (a tithi, a nakshatra, ...) and when it holds."""
    index: int          # position in its cycle, 0-based
    name_en: str
    name_te: str
    start: datetime
    end: datetime


@dataclass
class Panchangam:
    date: date
    place: str
    place_te: str
    sunrise: datetime
    sunset: datetime
    next_sunrise: datetime
    vara: tuple[str, str]
    samvatsara: tuple[str, str]
    ayana: tuple[str, str]
    ritu: tuple[str, str]
    masa: tuple[str, str]
    adhika_masa: bool
    paksha: tuple[str, str]
    sun_rashi: tuple[str, str]
    moon_rashi: tuple[str, str]
    tithi: list[Span]
    nakshatra: list[Span]
    yoga: list[Span]
    karana: list[Span]
    timings: list[TimeWindow] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-friendly form. This is what the language model's tool returns."""
        def conv(v):
            if isinstance(v, (datetime, date)):
                return v.isoformat()
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        return conv(asdict(self))


# --------------------------------------------------------------------------
# Naming helpers
# --------------------------------------------------------------------------

def tithi_name(i: int) -> tuple[str, str]:
    """i in 0..29. 0..14 are Shukla (waxing), 15..29 Krishna (waning)."""
    if i == 29:
        return names.AMAVASYA
    return names.TITHIS[i % 15]


def karana_name(i: int) -> tuple[str, str]:
    """i in 0..59, one karana per half tithi."""
    if i == 0:
        return names.KARANA_KIMSTUGHNA
    if i >= 57:
        return names.KARANAS_FIXED_END[i - 57]
    return names.KARANAS_MOVABLE[(i - 1) % 7]


# --------------------------------------------------------------------------
# Spans
# --------------------------------------------------------------------------

def spans_jd(angle_fn: Callable[[float], float], seg_deg: float, count: int,
             jd_from: float, jd_to: float) -> list[tuple[int, float, float]]:
    """Every segment of an increasing angle that overlaps [jd_from, jd_to),
    as (index, start_jd, end_jd)."""
    out = []
    idx = int(angle_fn(jd_from) // seg_deg) % count
    start = astro.find_previous_crossing(angle_fn, idx * seg_deg, jd_from, search_back=2.0)
    while start < jd_to:
        end = astro.find_crossing(angle_fn, ((idx + 1) % count) * seg_deg,
                                  start + 1e-3, max_days=3.0)
        out.append((idx, start, end))
        start, idx = end, (idx + 1) % count
    return out


def _spans(angle_fn, seg_deg, count, name_fn: Callable[[int], tuple[str, str]],
           jd_from, jd_to, tz) -> list[Span]:
    """spans_jd with names and local times attached."""
    return [Span(i, *name_fn(i), astro.jd_to_datetime(s, tz), astro.jd_to_datetime(e, tz))
            for i, s, e in spans_jd(angle_fn, seg_deg, count, jd_from, jd_to)]


# --------------------------------------------------------------------------
# Month and year
# --------------------------------------------------------------------------

def lunar_month(jd: float) -> tuple[int, bool]:
    """Amanta lunar month (0 = Chaitra) and whether it is an adhika masa.

    A month runs from one new moon (amavasya end) to the next. It is named
    after the solar sign the Sun enters during it, which equals the Sun's
    sign at the opening new moon plus one. If the Sun is in the same sign at
    both new moons, no sankranti happened: the month is adhika (extra).
    """
    prev_nm = astro.find_previous_crossing(astro.elongation, 0.0, jd, search_back=32.0)
    next_nm = astro.find_crossing(astro.elongation, 0.0, jd + 1e-3, max_days=32.0)
    r_prev = int(astro.sun_longitude(prev_nm) // RASHI_DEG)
    r_next = int(astro.sun_longitude(next_nm) // RASHI_DEG)
    return (r_prev + 1) % 12, r_prev == r_next


def _sunrise_on(d: date, place: Place) -> float:
    midnight = datetime.combine(d, time(0, 0), place.tz)
    return astro.next_sunrise(astro.datetime_to_jd(midnight), place.lat, place.lon, place.alt)


@lru_cache(maxsize=256)
def ugadi(year: int, place: Place) -> date:
    """Date of Ugadi (Chaitra Shukla Padyami, Telugu new year) in `year`.

    Ugadi is the day on which Padyami is in force at sunrise. If Padyami
    begins after one sunrise and ends before the next (a "kshaya" tithi,
    touching no sunrise), Ugadi is the day on which it begins.
    """
    jd = swe.julday(year, 2, 1, 0.0)
    while True:
        new_moon = astro.find_crossing(astro.elongation, 0.0, jd, max_days=35.0)
        masa, adhika = lunar_month(new_moon + 1.0)
        if masa == 0 and not adhika:
            break
        jd = new_moon + 1.0
    padyami_end = astro.find_crossing(astro.elongation, TITHI_DEG, new_moon, max_days=3.0)
    day = astro.jd_to_datetime(new_moon, place.tz).date()
    if new_moon <= _sunrise_on(day, place):
        return day
    nxt = day + timedelta(days=1)
    if _sunrise_on(nxt, place) < padyami_end:
        return nxt
    return day


def samvatsara_index(d: date, place: Place) -> int:
    """60-year cycle index; the year changes on Ugadi.
    The samvatsara that began at Ugadi 1987 was Prabhava (index 0)."""
    year = d.year if d >= ugadi(d.year, place) else d.year - 1
    return (year - 1987) % 60


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def compute_panchangam(d: date, place: Place | str = DEFAULT_CITY) -> Panchangam:
    """Full Panchangam for civil date `d` at `place` (sunrise to next sunrise)."""
    if isinstance(place, str):
        place = get_place(place)
    tz = place.tz

    sunrise = _sunrise_on(d, place)
    sunset = astro.next_sunset(sunrise, place.lat, place.lon, place.alt)
    next_sunrise = astro.next_sunrise(sunset, place.lat, place.lon, place.alt)
    prev_sunset = astro.next_sunset(sunrise - 1.0, place.lat, place.lon, place.alt)

    weekday = (d.weekday() + 1) % 7  # Python: Monday=0 -> ours: Sunday=0

    tithis = _spans(astro.elongation, TITHI_DEG, 30, tithi_name, sunrise, next_sunrise, tz)
    naks = _spans(astro.moon_longitude, NAKSHATRA_DEG, 27,
                  lambda i: names.NAKSHATRAS[i], sunrise, next_sunrise, tz)
    yogas = _spans(astro.sun_plus_moon, YOGA_DEG, 27,
                   lambda i: names.YOGAS[i], sunrise, next_sunrise, tz)
    karanas = _spans(astro.elongation, KARANA_DEG, 60, karana_name, sunrise, next_sunrise, tz)

    masa, adhika = lunar_month(sunrise)
    sun_lon = astro.sun_longitude(sunrise)
    moon_lon = astro.moon_longitude(sunrise)
    uttarayana = sun_lon >= 270.0 or sun_lon < 90.0

    # Nakshatras from a day earlier, because the varjyam of yesterday's
    # nakshatra can spill into today.
    nak_jd = spans_jd(astro.moon_longitude, NAKSHATRA_DEG, 27, sunrise - 1.2, next_sunrise)

    timings = day_timings(weekday, sunrise, sunset, next_sunrise, prev_sunset, nak_jd, tz)

    return Panchangam(
        date=d,
        place=place.name_en,
        place_te=place.name_te,
        sunrise=astro.jd_to_datetime(sunrise, tz),
        sunset=astro.jd_to_datetime(sunset, tz),
        next_sunrise=astro.jd_to_datetime(next_sunrise, tz),
        vara=names.VARAS[weekday],
        samvatsara=names.SAMVATSARAS[samvatsara_index(d, place)],
        ayana=names.AYANAS[0 if uttarayana else 1],
        ritu=names.RITUS[masa // 2],
        masa=names.MASAS[masa],
        adhika_masa=adhika,
        paksha=names.PAKSHAS[0 if tithis[0].index < 15 else 1],
        sun_rashi=names.RASHIS[int(sun_lon // RASHI_DEG)],
        moon_rashi=names.RASHIS[int(moon_lon // RASHI_DEG)],
        tithi=tithis,
        nakshatra=naks,
        yoga=yogas,
        karana=karanas,
        timings=timings,
    )
