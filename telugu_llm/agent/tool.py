"""The tool the model calls: a compact view of the Panchangam engine.

The full engine output is ~3,400 characters (over 1,000 tokens), more than
the small model's context. So the model asks only for the fields the
question needs, and gets back short, display-ready values it can copy
into its answer:

    call:   {"date": "tomorrow", "city": "hyderabad", "fields": ["rahu_kalam"]}
    result: {"date": "2026-12-21", "date_text": "21 Dec 2026", "day": "Monday",
             "day_te": "సోమవారం", "city": "Hyderabad", "city_te": "హైదరాబాద్",
             "rahu_kalam": ["07:58 AM - 09:21 AM"]}

Relative dates are resolved here, not by the model: date arithmetic is
something a small model gets wrong and a few lines of code get right.
The model only has to recognise the phrase and write one of:

    today, tomorrow, day_after_tomorrow, yesterday
    +3, -7                        days from today ("in 3 days", "a week ago")
    next_sunday                   first Sunday after today ("vacche aadivaaram")
    this_saturday                 first Saturday from today on ("ee shanivaram")
    last_friday                   most recent Friday before today ("poyina shukravaram")
    12-25                         month-day without a year: the occurrence from
                                  30 days ago to 11 months ahead ("25 December",
                                  asked on 20 Dec, is this year; "1 January" is
                                  next year's)
    2027-01-14                    a full date
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from functools import lru_cache

from panchangam import CITIES, compute_panchangam
from panchangam.__main__ import _t

RELATIVE = {"today": 0, "tomorrow": 1, "day_after_tomorrow": 2, "yesterday": -1}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

TIME_FIELDS = ["rahu_kalam", "yamagandam", "gulika_kalam", "durmuhurtham", "varjyam",
               "amrita_kalam", "abhijit_muhurtham", "brahma_muhurtham"]
SPAN_FIELDS = ["tithi", "nakshatra", "yoga", "karana"]
NAME_FIELDS = ["vara", "masa", "paksha", "samvatsara"]
CLOCK_FIELDS = ["sunrise", "sunset"]
LIST_FIELDS = ["good_times", "bad_times"]
SUMMARY = ["samvatsara", "masa", "paksha", "tithi", "nakshatra", "sunrise", "sunset",
           "rahu_kalam"]
FIELDS = TIME_FIELDS + SPAN_FIELDS + NAME_FIELDS + CLOCK_FIELDS + LIST_FIELDS + ["summary"]


@lru_cache(maxsize=4096)
def _panchangam(d: date, city: str):
    return compute_panchangam(d, city)


def resolve_date(value: str, today: date) -> date:
    v = str(value).strip().lower()
    if v in RELATIVE:
        return today + timedelta(days=RELATIVE[v])
    if re.fullmatch(r"[+-]\d{1,3}", v):
        return today + timedelta(days=int(v))
    m = re.fullmatch(r"(next|this|last)_([a-z]+)", v)
    if m and m.group(2) in WEEKDAYS:
        ahead = (WEEKDAYS.index(m.group(2)) - today.weekday()) % 7
        if m.group(1) == "this":
            return today + timedelta(days=ahead)
        if m.group(1) == "next":
            return today + timedelta(days=ahead or 7)
        return today - timedelta(days=(7 - ahead) % 7 or 7)
    m = re.fullmatch(r"(\d{1,2})-(\d{1,2})", v)
    if m:
        for y in (today.year - 1, today.year, today.year + 1):
            try:
                d = date(y, int(m.group(1)), int(m.group(2)))
            except ValueError:
                continue
            if today - timedelta(days=30) <= d <= today + timedelta(days=335):   # 366 days: leap years
                return d
        raise ValueError(f"no such date near {today}: {value}")
    return date.fromisoformat(v)


def _window(w, ref: date) -> str:
    return f"{_t(w.start, ref)} - {_t(w.end, ref)}"


def _field(p, name: str) -> object:
    ref = p.date
    if name in TIME_FIELDS:
        return [_window(w, ref) for w in p.timings if w.key == name]
    if name in SPAN_FIELDS:
        spans = getattr(p, name)[:2]
        return [{"en": s.name_en, "te": s.name_te, "until": _t(s.end, ref)} for s in spans]
    if name == "masa":
        en, te = p.masa
        if p.adhika_masa:
            en, te = f"Adhika {en}", f"అధిక {te}"
        return {"en": en, "te": te}
    if name in NAME_FIELDS:
        en, te = getattr(p, name)
        return {"en": en, "te": te}
    if name in CLOCK_FIELDS:
        return _t(getattr(p, name), ref)
    if name in LIST_FIELDS:
        quality = "good" if name == "good_times" else "bad"
        return [{"en": w.name_en, "te": w.name_te, "time": _window(w, ref)}
                for w in p.timings if w.quality == quality]
    raise KeyError(name)


def run(call: dict, today: date) -> dict:
    """Execute one tool call. Errors come back as {"error": ...} so the
    model can explain them instead of the program crashing."""
    city = str(call.get("city", "hyderabad")).lower()
    if city not in CITIES:
        return {"error": "unknown_city", "city": city}
    try:
        d = resolve_date(str(call.get("date", "today")), today)
    except ValueError:
        return {"error": "bad_date", "date": call.get("date")}
    fields = call.get("fields") or ["summary"]
    unknown = [f for f in fields if f not in FIELDS]
    if unknown:
        return {"error": "unknown_field", "fields": unknown}
    if "summary" in fields:
        fields = SUMMARY + [f for f in fields if f != "summary" and f not in SUMMARY]

    p = _panchangam(d, city)
    vara_en, vara_te = p.vara
    out = {"date": d.isoformat(), "date_text": d.strftime("%d %b %Y"),
           "day": vara_en, "day_te": vara_te, "city": p.place, "city_te": p.place_te}
    for f in fields:
        out[f] = _field(p, f)
    return out


def today_ist() -> date:
    return (datetime.utcnow() + timedelta(hours=5, minutes=30)).date()
