from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from faceattend.attendance import AttendanceEngine
from faceattend.config import AttendanceConfig
from faceattend.storage import Store

TZ = ZoneInfo("Asia/Kolkata")
MON = date(2026, 12, 7)   # a Monday
SAT = date(2026, 12, 12)


def at(d, hh, mm, ss=0):
    return datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=TZ)


@pytest.fixture
def eng():
    store = Store(":memory:")
    cfg = AttendanceConfig(holidays=["2026-12-25"])
    e = AttendanceEngine(store, cfg)
    store.add_person("Riya Sen", "CSE", person_id="r1")
    store.add_person("Arjun Das", "CSE", person_id="a2")
    store.add_person("Night Guard", "Ops", person_id="g3", shift_start="21:00", shift_end="06:00")
    return e


def test_on_time_then_checkout(eng):
    r = eng.record("r1", at(MON, 9, 35))
    assert r["status"] == "present" and r["check_out"] is None
    r = eng.record("r1", at(MON, 17, 45))
    assert r["check_out"].startswith("2026-12-07T17:45")


def test_late_after_grace(eng):
    r = eng.record("a2", at(MON, 9, 52))
    assert r["status"] == "late" and r["late_minutes"] == 22


def test_cooldown_suppresses_repeats(eng):
    assert eng.record("r1", at(MON, 9, 0)) is not None
    assert eng.record("r1", at(MON, 9, 0, 30)) is None
    assert eng.record("r1", at(MON, 9, 1, 1)) is not None
    n = eng.store.query("SELECT COUNT(*) AS n FROM events")[0]["n"]
    assert n == 2


def test_weekend_and_holiday(eng):
    assert eng.record("r1", at(SAT, 11, 0))["status"] == "off_day"
    assert eng.record("r1", at(date(2026, 12, 25), 11, 0))["status"] == "off_day"


def test_per_person_shift(eng):
    assert eng.record("g3", at(MON, 20, 58))["status"] == "present"


def test_out_of_order_event_becomes_check_in(eng):
    eng.record("r1", at(MON, 10, 0))
    eng.cfg.cooldown_seconds = 0
    r = eng.record("r1", at(MON, 9, 20))
    assert r["check_in"].startswith("2026-12-07T09:20")
    assert r["status"] == "present"
    assert r["check_out"].startswith("2026-12-07T10:00")


def test_day_report(eng):
    eng.record("r1", at(MON, 9, 31))
    eng.record("r1", at(MON, 15, 0))
    rep = {r["person_id"]: r for r in eng.day_report(MON, now=at(MON, 19, 0))}
    assert rep["r1"]["early_leave"] is True
    assert rep["r1"]["hours"] == pytest.approx(5.48, abs=0.01)
    assert rep["a2"]["status"] == "absent"
    # before the shift starts nobody is absent yet
    early = {r["person_id"]: r for r in eng.day_report(MON, now=at(MON, 8, 0))}
    assert early["a2"]["status"] == "not_yet"
    s = eng.summary(MON, now=at(MON, 19, 0))
    assert s["present"] == 1 and s["early_leave"] == 1 and s["total"] == 3


def test_unknown_person_raises(eng):
    with pytest.raises(KeyError):
        eng.record("nobody", at(MON, 9, 0))
