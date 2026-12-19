"""Command line:  python -m panchangam [--date YYYY-MM-DD] [--city NAME] [--lang te|en] [--json]"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta

from .cities import CITIES, DEFAULT_CITY, get_place
from .core import Panchangam, compute_panchangam

LABELS = {
    "en": {"title": "Panchangam", "sunrise": "Sunrise", "sunset": "Sunset",
           "samvatsara": "Year", "ayana": "Ayana", "ritu": "Season", "masa": "Month",
           "adhika": "Adhika", "paksha": "Paksha", "vara": "Day", "tithi": "Tithi",
           "nakshatra": "Nakshatra", "yoga": "Yoga", "karana": "Karana",
           "sun_rashi": "Sun sign", "moon_rashi": "Moon sign", "until": "until",
           "bad": "Times to avoid", "good": "Auspicious times"},
    "te": {"title": "పంచాంగం", "sunrise": "సూర్యోదయం", "sunset": "సూర్యాస్తమయం",
           "samvatsara": "సంవత్సరం", "ayana": "అయనం", "ritu": "ఋతువు", "masa": "మాసం",
           "adhika": "అధిక", "paksha": "పక్షం", "vara": "వారం", "tithi": "తిథి",
           "nakshatra": "నక్షత్రం", "yoga": "యోగం", "karana": "కరణం",
           "sun_rashi": "సూర్య రాశి", "moon_rashi": "చంద్ర రాశి", "until": "వరకు",
           "bad": "వర్జించవలసిన సమయాలు", "good": "శుభ సమయాలు"},
}


def _t(dt: datetime, ref: date) -> str:
    """Clock time rounded to the nearest minute, as published panchangams do."""
    dt = (dt + timedelta(seconds=30)).replace(second=0, microsecond=0)
    s = dt.strftime("%I:%M %p")
    if dt.date() != ref:
        s += dt.strftime(" (%d %b)")
    return s


def render(p: Panchangam, lang: str) -> str:
    L = LABELS[lang]
    pick = 1 if lang == "te" else 0
    place = p.place_te if lang == "te" else p.place
    lines = [f"{L['title']}: {p.date.strftime('%d %b %Y')}, {place}",
             f"{L['sunrise']}: {_t(p.sunrise, p.date)}    {L['sunset']}: {_t(p.sunset, p.date)}",
             ""]
    masa = p.masa[pick] + (f" ({L['adhika']})" if p.adhika_masa else "")
    for key, val in [("samvatsara", p.samvatsara[pick]), ("ayana", p.ayana[pick]),
                     ("ritu", p.ritu[pick]), ("masa", masa), ("paksha", p.paksha[pick]),
                     ("vara", p.vara[pick]), ("sun_rashi", p.sun_rashi[pick]),
                     ("moon_rashi", p.moon_rashi[pick])]:
        lines.append(f"{L[key]}: {val}")
    lines.append("")
    for key, spans in [("tithi", p.tithi), ("nakshatra", p.nakshatra),
                       ("yoga", p.yoga), ("karana", p.karana)]:
        if lang == "te":   # Telugu: "<name> <time> వరకు"
            parts = [f"{s.name_te} {_t(s.end, p.date)} {L['until']}" for s in spans]
        else:              # English: "<name> until <time>"
            parts = [f"{s.name_en} {L['until']} {_t(s.end, p.date)}" for s in spans]
        lines.append(f"{L[key]}: " + ", ".join(parts))
    for quality in ("bad", "good"):
        lines += ["", L[quality] + ":"]
        for w in p.timings:
            if w.quality == quality:
                name = w.name_te if lang == "te" else w.name_en
                lines.append(f"  {name}: {_t(w.start, p.date)} - {_t(w.end, p.date)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m panchangam",
                                 description="Telugu Panchangam for a date and place.")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--city", default=DEFAULT_CITY, help=f"one of: {', '.join(sorted(CITIES))}")
    ap.add_argument("--lat", type=float, help="custom latitude (use with --lon)")
    ap.add_argument("--lon", type=float, help="custom longitude (use with --lat)")
    ap.add_argument("--lang", choices=["te", "en"], default="te")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args(argv)

    d = date.fromisoformat(a.date) if a.date else date.today()
    if a.lat is not None and a.lon is not None:
        from .cities import Place
        place = Place("custom", f"{a.lat:.4f}, {a.lon:.4f}", f"{a.lat:.4f}, {a.lon:.4f}", a.lat, a.lon)
    else:
        place = get_place(a.city)

    p = compute_panchangam(d, place)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.json:
        print(json.dumps(p.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(render(p, a.lang))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
