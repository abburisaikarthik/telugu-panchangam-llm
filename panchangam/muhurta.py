"""Good and bad time windows of a day.

All of these are fractions of the actual daytime (sunrise to sunset) or
night (sunset to next sunrise) at the place, never fixed clock times:

  * Rahu Kalam, Yamagandam, Gulika Kalam: daytime split into 8 equal parts;
    the weekday decides which part each one occupies.
  * Muhurtams: daytime and night each split into 15 muhurtams.
    Durmuhurtham is one or two of them, by weekday. Abhijit is the 8th
    (midday) day muhurtam. Brahma Muhurtham is the 14th of the previous
    night, i.e. the second-to-last muhurtam before sunrise.
  * Varjyam and Amrita Kalam: each nakshatra has a fixed starting ghati
    (1 ghati = 1/60 of that nakshatra's actual duration); each window lasts
    4 ghatis.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from . import astro, names

# 1-based eighth of the daytime, indexed by weekday (0 = Sunday).
RAHU_PART = [8, 2, 7, 5, 6, 4, 3]
YAMA_PART = [5, 4, 3, 2, 1, 7, 6]
GULIKA_PART = [7, 6, 5, 4, 3, 2, 1]

# Durmuhurtham: (period, 1-based muhurtam of 15), indexed by weekday.
DURMUHURTHAM = [
    [("day", 14)],                  # Sunday
    [("day", 9), ("day", 12)],      # Monday
    [("day", 4), ("night", 7)],     # Tuesday
    [("day", 8)],                   # Wednesday
    [("day", 6), ("day", 12)],      # Thursday
    [("day", 4), ("day", 9)],       # Friday
    [("day", 1), ("day", 2)],       # Saturday
]

# Starting ghati(s) of Varjyam (tyajyam) for each nakshatra, Ashwini first.
# Moola has two Varjyam windows. Every value was checked against Drik
# Panchang (Hyderabad) except Revati's; see tests/test_published.py.
VARJYAM_GHATI = [(50,), (24,), (30,), (40,), (14,), (21,), (30,), (20,), (32,),
                 (30,), (20,), (18,), (21,), (20,), (14,), (14,), (10,), (14,),
                 (20, 56), (24,), (20,), (10,), (10,), (18,), (16,), (24,), (30,)]

# Starting ghati of Amrita Kalam for each nakshatra, Ashwini first.
AMRITA_GHATI = [(42,), (48,), (54,), (52,), (38,), (35,), (54,), (44,), (56,),
                (54,), (44,), (42,), (45,), (44,), (38,), (38,), (34,), (38,),
                (44,), (48,), (44,), (34,), (34,), (42,), (40,), (48,), (54,)]

WINDOW_GHATIS = 4


@dataclass
class TimeWindow:
    key: str            # e.g. "rahu_kalam"; see names.TIMINGS
    name_en: str
    name_te: str
    quality: str        # "bad" (avoid) or "good" (auspicious)
    start: datetime
    end: datetime


def _window(key: str, quality: str, start_jd: float, end_jd: float, tz) -> TimeWindow:
    en, te = names.TIMINGS[key]
    return TimeWindow(key, en, te, quality,
                      astro.jd_to_datetime(start_jd, tz), astro.jd_to_datetime(end_jd, tz))


def _nakshatra_windows(key: str, quality: str, table: list[tuple[int, ...]],
                       nakshatras: list[tuple[int, float, float]],
                       day_start: float, day_end: float, tz) -> list[TimeWindow]:
    out = []
    for idx, n_start, n_end in nakshatras:
        ghati = (n_end - n_start) / 60.0
        for g in table[idx]:
            s = n_start + g * ghati
            e = s + WINDOW_GHATIS * ghati
            if e > day_start and s < day_end:   # overlaps this Hindu day
                out.append(_window(key, quality, s, e, tz))
    return out


def day_timings(weekday: int, sunrise: float, sunset: float, next_sunrise: float,
                prev_sunset: float, nakshatras: list[tuple[int, float, float]],
                tz) -> list[TimeWindow]:
    """All windows for one Hindu day, sorted by start time. Times in JD (UT)."""
    day_len = sunset - sunrise
    night_len = next_sunrise - sunset
    prev_night_len = sunrise - prev_sunset
    eighth = day_len / 8
    day_muh = day_len / 15
    night_muh = night_len / 15
    prev_night_muh = prev_night_len / 15

    def part(n: int) -> tuple[float, float]:
        return sunrise + (n - 1) * eighth, sunrise + n * eighth

    out = [
        _window("rahu_kalam", "bad", *part(RAHU_PART[weekday]), tz),
        _window("yamagandam", "bad", *part(YAMA_PART[weekday]), tz),
        _window("gulika_kalam", "bad", *part(GULIKA_PART[weekday]), tz),
    ]

    for period, n in DURMUHURTHAM[weekday]:
        base, length = (sunrise, day_muh) if period == "day" else (sunset, night_muh)
        out.append(_window("durmuhurtham", "bad",
                           base + (n - 1) * length, base + n * length, tz))

    # Abhijit is traditionally not observed on Wednesdays.
    if weekday != 3:
        out.append(_window("abhijit_muhurtham", "good",
                           sunrise + 7 * day_muh, sunrise + 8 * day_muh, tz))

    out.append(_window("brahma_muhurtham", "good",
                       sunrise - 2 * prev_night_muh, sunrise - prev_night_muh, tz))

    out += _nakshatra_windows("varjyam", "bad", VARJYAM_GHATI, nakshatras,
                              sunrise, next_sunrise, tz)
    out += _nakshatra_windows("amrita_kalam", "good", AMRITA_GHATI, nakshatras,
                              sunrise, next_sunrise, tz)

    out.sort(key=lambda w: w.start)
    return out
