"""Engine output vs. a published Panchangam.

Reference: Drik Panchang day pages for Hyderabad (geoname-id 1269843),
read in December 2026. Times are as printed (to the minute); "+1" means the
next calendar day. Publishers differ from each other by a minute or so
because of rounding and ephemeris choices, so we allow 2 minutes.
"""

from datetime import date, datetime, timedelta

import pytest

from panchangam import compute_panchangam

TOL = timedelta(minutes=2)


def at(d: date, hhmm: str) -> datetime:
    """'HH:MM' or 'HH:MM+1' on date d, in the result's own timezone."""
    plus = hhmm.endswith("+1")
    h, m = map(int, hhmm.removesuffix("+1").split(":"))
    return datetime(d.year, d.month, d.day, h, m) + timedelta(days=1 if plus else 0)


def close(actual: datetime, d: date, hhmm: str) -> bool:
    return abs(actual.replace(tzinfo=None) - at(d, hhmm)) <= TOL


_cache: dict[date, object] = {}


def pan(d: date):
    if d not in _cache:
        _cache[d] = compute_panchangam(d, "hyderabad")
    return _cache[d]


# --------------------------------------------------------------------------
# Full-day checks on four dates
# --------------------------------------------------------------------------

DAYS = {
    date(2026, 12, 19): dict(
        sunrise="06:40", sunset="17:46", vara="Saturday", masa="Margashira",
        paksha="Shukla Paksha", samvatsara="Parabhava", sun="Dhanus", moon="Meena",
        tithi=[("Dashami", "22:09")], nakshatra=[("Revati", "15:58")],
        yoga=[("Variyan", "10:35")], karana=[("Taitila", "10:48"), ("Garaja", "22:09")],
        rahu=("09:27", "10:50"), yama=("13:36", "15:00"), gulika=("06:40", "08:04"),
        abhijit=("11:51", "12:35"), brahma=("04:57", "05:49")),
    date(2026, 12, 23): dict(
        sunrise="06:42", sunset="17:48", vara="Wednesday", masa="Margashira",
        paksha="Shukla Paksha", samvatsara="Parabhava", sun="Dhanus", moon="Vrishabha",
        tithi=[("Chaturdashi", "10:47")],
        nakshatra=[("Rohini", "07:56"), ("Mrigashira", "04:53+1")],
        yoga=[("Shubha", "17:15")], karana=[("Vanija", "10:47"), ("Vishti", "20:53")],
        rahu=("12:15", "13:38"), yama=("08:06", "09:29"), gulika=("10:52", "12:15"),
        abhijit=None, brahma=("04:59", "05:51")),
    date(2026, 1, 15): dict(
        sunrise="06:50", sunset="18:02", vara="Thursday", masa="Pushya",
        paksha="Krishna Paksha", samvatsara="Vishvavasu", sun="Makara", moon="Vrischika",
        tithi=[("Dwadashi", "20:16")], nakshatra=[("Jyeshtha", "05:47+1")],
        yoga=[("Vriddhi", "20:38")], karana=[("Kaulava", "07:06"), ("Taitila", "20:16")],
        rahu=("13:50", "15:14"), yama=("06:50", "08:14"), gulika=("09:38", "11:02"),
        abhijit=("12:03", "12:48"), brahma=("05:07", "05:58")),
    # Ugadi 2026: Padyami starts after sunrise and ends before the next one.
    date(2026, 3, 19): dict(
        sunrise="06:21", sunset="18:27", vara="Thursday", masa="Phalguna",
        paksha="Krishna Paksha", samvatsara="Parabhava", sun="Meena", moon="Meena",
        tithi=[("Amavasya", "06:52"), ("Padyami", "04:52+1")],
        nakshatra=[("Uttarabhadra", "04:05+1")], yoga=[("Shukla", "01:17+1")],
        karana=[("Nagava", "06:52"), ("Kimstughna", "17:55"), ("Bava", "04:52+1")],
        rahu=("13:55", "15:25"), yama=("06:21", "07:52"), gulika=("09:23", "10:53"),
        abhijit=("12:00", "12:48"), brahma=("04:46", "05:34")),
}


@pytest.mark.parametrize("d", list(DAYS), ids=str)
def test_day(d):
    exp, p = DAYS[d], pan(d)
    assert close(p.sunrise, d, exp["sunrise"])
    assert close(p.sunset, d, exp["sunset"])
    assert p.vara[0] == exp["vara"]
    assert p.masa[0] == exp["masa"]
    assert p.paksha[0] == exp["paksha"]
    assert p.samvatsara[0] == exp["samvatsara"]
    assert p.sun_rashi[0] == exp["sun"]
    assert p.moon_rashi[0] == exp["moon"]

    for key in ("tithi", "nakshatra", "yoga", "karana"):
        spans = getattr(p, key)
        for i, (name, end) in enumerate(exp[key]):
            assert spans[i].name_en == name, f"{key}[{i}]"
            assert close(spans[i].end, d, end), f"{key} {name} ends {spans[i].end}"

    by_key = {}
    for w in p.timings:
        by_key.setdefault(w.key, []).append(w)
    for key, tk in [("rahu", "rahu_kalam"), ("yama", "yamagandam"),
                    ("gulika", "gulika_kalam"), ("abhijit", "abhijit_muhurtham"),
                    ("brahma", "brahma_muhurtham")]:
        if exp[key] is None:
            assert tk not in by_key
            continue
        (w,) = by_key[tk]
        assert close(w.start, d, exp[key][0]) and close(w.end, d, exp[key][1]), \
            f"{tk}: {w.start:%H:%M}-{w.end:%H:%M}"


# --------------------------------------------------------------------------
# Durmuhurtham, Varjyam and Amrita Kalam over 29 days
# --------------------------------------------------------------------------

DURMUHURTHAM = {
    "2026-12-19": ["06:40-07:25"],
    "2026-12-20": ["16:18-17:02"],
    "2026-12-21": ["12:36-13:21", "14:50-15:34"],
    "2026-12-22": ["08:55-09:39", "22:57-23:49"],
    "2026-12-23": ["11:53-12:37"],
    "2026-12-24": ["10:25-11:09", "14:51-15:35"],
    "2026-12-25": ["08:57-09:41", "12:38-13:23"],
    "2026-12-26": ["06:44-07:28", "07:28-08:13"],
    "2026-12-27": ["16:21-17:06"],
    "2026-12-28": ["12:40-13:24", "14:53-15:38"],
    "2026-12-29": ["08:58-09:43", "23:01-23:53"],
    "2026-12-30": ["11:56-12:41"],
    "2026-12-31": ["10:28-11:13", "14:55-15:39"],
    "2027-01-01": ["09:00-09:44", "12:42-13:26"],
    "2027-01-02": ["06:47-07:31", "07:31-08:16"],
    "2026-01-12": ["12:47-13:32", "15:01-15:46"],
    "2026-01-13": ["09:04-09:48"],
    "2026-01-14": ["12:03-12:48"],
    "2026-01-15": ["10:34-11:18", "15:02-15:47"],
    "2026-01-16": ["09:04-09:49", "12:48-13:33"],
    "2026-01-17": ["06:50-07:35", "07:35-08:19"],
    "2026-01-18": ["16:34-17:19"],
    "2026-01-19": ["12:49-13:34", "15:04-15:49"],
    "2026-01-20": ["09:05-09:50", "23:11-00:02+1"],
    "2026-01-21": ["12:05-12:50"],
    "2026-01-22": ["10:35-11:20", "15:06-15:51"],
    "2026-03-19": ["10:23-11:11", "15:13-16:02"],
}

VARJYAM = {
    "2026-12-19": [],
    "2026-12-20": ["11:06-12:37", "23:48-01:17+1"],
    "2026-12-21": ["23:57-01:23+1"],
    "2026-12-22": ["00:52+1-02:17+1"],
    "2026-12-23": ["12:49-14:13"],
    "2026-12-24": ["12:12-13:35"],
    "2026-12-25": ["12:18-13:42", "05:57+1-07:23+1"],
    "2026-12-27": ["07:52-09:19", "05:18+1-06:48+1"],
    "2026-12-28": ["00:16+1-01:49+1"],
    "2026-12-29": ["22:53-00:28+1"],
    "2026-12-30": ["00:13+1-01:52+1"],
    "2026-12-31": ["00:38+1-02:19+1"],
    "2027-01-01": ["23:31-01:14+1"],
    "2027-01-02": ["01:27+1-03:12+1"],
    "2026-01-12": ["03:23+1-05:11+1"],
    "2026-01-13": ["04:36+1-06:24+1"],
    "2026-01-14": [],
    "2026-01-15": ["09:18-11:05"],
    "2026-01-16": ["14:36-16:21", "06:26+1-08:12+1"],   # Moola has two
    "2026-01-17": ["18:37-20:21"],
    "2026-01-18": ["18:46-20:29"],
    "2026-01-19": ["16:04-17:45"],
    "2026-01-20": ["17:15-18:54"],
    "2026-01-21": ["21:19-22:56"],
    "2026-01-22": ["20:52-22:29"],
    "2026-03-19": ["14:26-15:57"],
}

AMRITA = {
    "2026-12-19": ["13:35-15:10"],
    "2026-12-20": ["08:02-09:34"],
    "2026-12-21": ["08:42-10:11"],
    "2026-12-22": ["08:35-10:02", "05:07+1-06:31+1"],
    "2026-12-23": ["21:12-22:36"],
    "2026-12-24": ["17:04-18:28"],
    "2026-12-25": ["20:43-22:07"],
    "2026-12-26": ["14:30-15:56"],
    "2026-12-27": ["16:37-18:04"],
    "2026-12-28": ["14:18-15:48"],
    "2026-12-29": ["09:32-11:05"],
    "2026-12-30": ["08:26-10:02"],
    "2026-12-31": ["10:04-11:42"],
    "2027-01-01": ["10:45-12:26"],
    "2027-01-02": ["09:51-11:34"],
    "2026-01-12": ["11:14-13:01"],
    "2026-01-13": ["14:12-16:00"],
    "2026-01-14": ["15:23-17:10"],
    "2026-01-15": ["19:59-21:46"],
    "2026-01-16": ["01:09+1-02:55+1"],
    "2026-01-17": ["05:01+1-06:45+1"],
    "2026-01-18": ["05:02+1-06:44+1"],
    "2026-01-19": ["02:10+1-03:51+1"],
    "2026-01-20": ["03:12+1-04:51+1"],
    "2026-01-21": [],
    "2026-01-22": ["07:06-08:44", "06:31+1-08:07+1"],
    "2026-03-19": ["23:32-01:03+1"],
}


def _check_windows(day: str, ranges: list[str], key: str, exact: bool):
    d = date.fromisoformat(day)
    got = [w for w in pan(d).timings if w.key == key]
    for r in ranges:
        s, e = r.split("-")
        assert any(close(w.start, d, s) and close(w.end, d, e) for w in got), \
            f"{key} {r} on {day}; engine has " + \
            ", ".join(f"{w.start:%d %H:%M}-{w.end:%d %H:%M}" for w in got)
    if exact:
        assert len(got) == len(ranges), f"{key} on {day}: expected {ranges}"


# Days where our extract of the page caught only the first window (Drik
# prints the second one as an unlabeled line). The rule itself is confirmed
# by the other Saturdays and Tuesdays above.
DURMUHURTHAM_PARTIAL = {"2026-12-19", "2026-01-13"}


@pytest.mark.parametrize("day", list(DURMUHURTHAM))
def test_durmuhurtham(day):
    _check_windows(day, DURMUHURTHAM[day], "durmuhurtham",
                   exact=day not in DURMUHURTHAM_PARTIAL)


@pytest.mark.parametrize("day", list(VARJYAM))
def test_varjyam(day):
    # The engine also lists a window on the day it ends if it straddles
    # sunrise; Drik prints it only on the day it starts. So only check
    # that every published window is present.
    _check_windows(day, VARJYAM[day], "varjyam", exact=False)


@pytest.mark.parametrize("day", list(AMRITA))
def test_amrita(day):
    _check_windows(day, AMRITA[day], "amrita_kalam", exact=False)
