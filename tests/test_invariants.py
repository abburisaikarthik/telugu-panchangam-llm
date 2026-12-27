"""Properties that must hold for any date and place."""

import json
from datetime import date, timedelta

import pytest

from panchangam import CITIES, compute_panchangam
from panchangam.core import ugadi
from panchangam.cities import get_place

SAMPLE_DATES = [date(2024, 2, 29), date(2025, 6, 21), date(2026, 12, 19),
                date(2027, 9, 1), date(2030, 1, 1)]


@pytest.mark.parametrize("d", SAMPLE_DATES, ids=str)
def test_spans_are_contiguous_and_cover_the_day(d):
    p = compute_panchangam(d)
    for key in ("tithi", "nakshatra", "yoga", "karana"):
        spans = getattr(p, key)
        assert spans[0].start <= p.sunrise < spans[0].end, key
        assert spans[-1].end >= p.next_sunrise, key
        for a, b in zip(spans, spans[1:]):
            assert a.end == b.start, key


@pytest.mark.parametrize("d", SAMPLE_DATES, ids=str)
def test_kalams_are_eighths_of_daytime(d):
    p = compute_panchangam(d)
    eighth = (p.sunset - p.sunrise) / 8
    for w in p.timings:
        if w.key in ("rahu_kalam", "yamagandam", "gulika_kalam"):
            assert p.sunrise <= w.start and w.end <= p.sunset
            assert abs((w.end - w.start) - eighth) <= timedelta(seconds=2)


@pytest.mark.parametrize("year,expected", [
    (2023, date(2023, 3, 22)),
    (2024, date(2024, 4, 9)),
    (2025, date(2025, 3, 30)),
    (2026, date(2026, 3, 19)),
])
def test_ugadi(year, expected):
    assert ugadi(year, get_place("hyderabad")) == expected


def test_samvatsara_changes_on_ugadi():
    assert compute_panchangam(date(2025, 3, 29)).samvatsara[0] == "Krodhi"
    assert compute_panchangam(date(2025, 3, 30)).samvatsara[0] == "Vishvavasu"


@pytest.mark.parametrize("city", sorted(CITIES))
def test_every_city_works(city):
    p = compute_panchangam(date(2026, 12, 19), city)
    assert p.sunrise < p.sunset < p.next_sunrise


def test_location_matters():
    """Vizag is ~5 degrees east of Hyderabad: sunrise ~19 minutes earlier."""
    hyd = compute_panchangam(date(2026, 12, 19), "hyderabad")
    viz = compute_panchangam(date(2026, 12, 19), "visakhapatnam")
    diff = hyd.sunrise - viz.sunrise
    assert timedelta(minutes=12) < diff < timedelta(minutes=25)


def test_to_dict_is_json():
    d = compute_panchangam(date(2026, 12, 19)).to_dict()
    text = json.dumps(d, ensure_ascii=False)
    assert "రాహుకాలం" in text and d["tithi"][0]["name_en"] == "Dashami"


def test_boundary_a_fraction_of_a_second_before_the_search_start():
    # The nakshatra changed 0.46 s before sunrise - 1.2 days, where the span
    # search starts; the 1-second bisection reported it just after, and the
    # previous-crossing search used to fail with "no previous crossing found".
    p = compute_panchangam(date(2027, 2, 10), "hyderabad")
    for spans in (p.tithi, p.nakshatra, p.yoga, p.karana):
        for a, b in zip(spans, spans[1:]):
            assert a.end == b.start
        assert spans[0].start <= p.sunrise < spans[-1].end


def test_same_answer_in_any_thread():
    # Swiss Ephemeris settings are per thread; the server answers in request
    # threads, so a new thread (and several at once) must give the same result.
    from concurrent.futures import ThreadPoolExecutor
    days = [date(2026, 12, 21) + timedelta(days=i) for i in range(6)]
    want = [compute_panchangam(d, "hyderabad").to_dict() for d in days]
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(lambda d: compute_panchangam(d, "hyderabad").to_dict(), days))
    assert got == want
