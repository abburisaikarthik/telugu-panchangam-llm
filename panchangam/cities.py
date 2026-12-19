"""Known places. Timings depend on sunrise and sunset, so location matters.

Any other place can be used by building a `Place` with its own latitude and
longitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30), "IST")


@dataclass(frozen=True)
class Place:
    key: str
    name_en: str
    name_te: str
    lat: float          # degrees, north positive
    lon: float          # degrees, east positive
    alt: float = 0.0    # metres
    tz: timezone = IST


CITIES: dict[str, Place] = {p.key: p for p in [
    Place("hyderabad", "Hyderabad", "హైదరాబాద్", 17.3850, 78.4867, 505),
    Place("vijayawada", "Vijayawada", "విజయవాడ", 16.5062, 80.6480, 23),
    Place("visakhapatnam", "Visakhapatnam", "విశాఖపట్నం", 17.6868, 83.2185, 45),
    Place("tirupati", "Tirupati", "తిరుపతి", 13.6288, 79.4192, 162),
    Place("warangal", "Warangal", "వరంగల్", 17.9689, 79.5941, 302),
    Place("guntur", "Guntur", "గుంటూరు", 16.3067, 80.4365, 33),
    Place("nellore", "Nellore", "నెల్లూరు", 14.4426, 79.9865, 19),
    Place("kurnool", "Kurnool", "కర్నూలు", 15.8281, 78.0373, 281),
    Place("rajahmundry", "Rajahmundry", "రాజమహేంద్రవరం", 17.0005, 81.8040, 14),
    Place("kakinada", "Kakinada", "కాకినాడ", 16.9891, 82.2475, 2),
    Place("karimnagar", "Karimnagar", "కరీంనగర్", 18.4386, 79.1288, 264),
    Place("khammam", "Khammam", "ఖమ్మం", 17.2473, 80.1514, 107),
    Place("anantapur", "Anantapur", "అనంతపురం", 14.6819, 77.6006, 335),
    Place("chennai", "Chennai", "చెన్నై", 13.0827, 80.2707, 6),
    Place("bengaluru", "Bengaluru", "బెంగళూరు", 12.9716, 77.5946, 920),
]}

DEFAULT_CITY = "hyderabad"


def get_place(key: str) -> Place:
    try:
        return CITIES[key.strip().lower()]
    except KeyError:
        known = ", ".join(sorted(CITIES))
        raise KeyError(f"unknown city {key!r}; known cities: {known}") from None
