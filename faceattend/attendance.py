"""Attendance rules.

A sighting (person recognised at time t) is turned into attendance like this:

* repeated sightings of the same person within `cooldown_seconds` are
  dropped, a person standing in front of the camera should not create
  thirty events
* the first sighting of the day is the check-in. It is "late" if it comes
  after shift start + grace minutes, "off_day" on weekends and holidays
* every later sighting moves the check-out forward, so check-out is simply
  the last time the person was seen that day
* "absent" and "early_leave" are not stored, they are worked out when a
  day report is requested, because they depend on the time of the query
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .storage import Store


def _hm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


class AttendanceEngine:
    def __init__(self, store: Store, cfg):
        self.store = store
        self.cfg = cfg
        self.tz = ZoneInfo(cfg.timezone)
        self._last_seen: dict[str, datetime] = {}

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def is_off_day(self, d: date) -> bool:
        return d.weekday() in self.cfg.weekend_days or d.isoformat() in self.cfg.holidays

    def _shift(self, person: dict) -> tuple[time, time]:
        start = person.get("shift_start") or self.cfg.shift_start
        end = person.get("shift_end") or self.cfg.shift_end
        return _hm(start), _hm(end)

    def record(self, person_id: str, ts: datetime | None = None, camera: str = "",
               score: float | None = None, track_id: int | None = None,
               snapshot: str | None = None) -> dict | None:
        """Register a sighting. Returns the updated attendance row, or None if
        the sighting was suppressed by the cooldown."""
        ts = ts or self.now()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=self.tz)
        ts = ts.astimezone(self.tz)

        last = self._last_seen.get(person_id)
        if last is not None and timedelta(0) <= ts - last < timedelta(seconds=self.cfg.cooldown_seconds):
            return None
        self._last_seen[person_id] = ts

        person = self.store.get_person(person_id)
        if person is None:
            raise KeyError(f"unknown person {person_id}")

        iso = ts.isoformat(timespec="seconds")
        day = ts.date().isoformat()
        with self.store.lock:
            self.store.execute(
                "INSERT INTO events (person_id, ts, camera, score, track_id, snapshot) VALUES (?, ?, ?, ?, ?, ?)",
                (person_id, iso, camera, score, track_id, snapshot),
            )
            row = self.store.query("SELECT * FROM attendance WHERE day = ? AND person_id = ?", (day, person_id))
            if not row:
                status, late = self._check_in_status(person, ts)
                self.store.execute(
                    "INSERT INTO attendance (day, person_id, check_in, status, late_minutes) VALUES (?, ?, ?, ?, ?)",
                    (day, person_id, iso, status, late),
                )
            elif ts > datetime.fromisoformat(row[0]["check_in"]):
                self.store.execute(
                    "UPDATE attendance SET check_out = ? WHERE day = ? AND person_id = ?",
                    (iso, day, person_id),
                )
            elif ts < datetime.fromisoformat(row[0]["check_in"]):
                # out-of-order event (e.g. a second camera that lags): it becomes the new check-in
                status, late = self._check_in_status(person, ts)
                self.store.execute(
                    "UPDATE attendance SET check_in = ?, check_out = COALESCE(check_out, ?), status = ?, "
                    "late_minutes = ? WHERE day = ? AND person_id = ?",
                    (iso, row[0]["check_in"], status, late, day, person_id),
                )
            return self.store.query("SELECT * FROM attendance WHERE day = ? AND person_id = ?", (day, person_id))[0]

    def _check_in_status(self, person: dict, ts: datetime) -> tuple[str, int]:
        if self.is_off_day(ts.date()):
            return "off_day", 0
        start, _ = self._shift(person)
        start_dt = datetime.combine(ts.date(), start, tzinfo=self.tz)
        late_by = (ts - start_dt).total_seconds() / 60.0
        if late_by > self.cfg.grace_minutes:
            return "late", int(round(late_by))
        return "present", 0

    def day_report(self, day: date | None = None, now: datetime | None = None) -> list[dict]:
        now = now or self.now()
        day = day or now.date()
        rows = self.store.query("SELECT * FROM attendance WHERE day = ?", (day.isoformat(),))
        rows = {r["person_id"]: r for r in rows}
        off = self.is_off_day(day)
        report = []
        for p in self.store.list_people():
            start, end = self._shift(p)
            end_dt = datetime.combine(day, end, tzinfo=self.tz)
            r = rows.get(p["id"])
            item = {
                "person_id": p["id"], "name": p["name"], "department": p["department"],
                "check_in": None, "check_out": None, "status": "off_day" if off else "absent",
                "late_minutes": 0, "early_leave": False, "hours": 0.0,
            }
            if r is None:
                # nobody is absent before their shift has even started
                if not off and now < datetime.combine(day, start, tzinfo=self.tz):
                    item["status"] = "not_yet"
                report.append(item)
                continue
            item.update(check_in=r["check_in"], check_out=r["check_out"], status=r["status"],
                        late_minutes=r["late_minutes"])
            if r["check_out"]:
                cin = datetime.fromisoformat(r["check_in"])
                cout = datetime.fromisoformat(r["check_out"])
                item["hours"] = round((cout - cin).total_seconds() / 3600, 2)
            if not off and now >= end_dt:
                last = datetime.fromisoformat(r["check_out"] or r["check_in"])
                item["early_leave"] = last < end_dt - timedelta(minutes=self.cfg.early_leave_minutes)
            report.append(item)
        return report

    def summary(self, day: date | None = None, now: datetime | None = None) -> dict:
        rep = self.day_report(day, now)
        counts: dict[str, int] = {}
        for r in rep:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        counts["early_leave"] = sum(1 for r in rep if r["early_leave"])
        counts["total"] = len(rep)
        return counts
