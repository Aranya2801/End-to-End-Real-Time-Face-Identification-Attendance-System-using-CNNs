"""HTTP API and dashboard.

Run with `python -m faceattend serve`. The camera loop (`python -m
faceattend run`) can run in the same process (--with-camera) or in a
separate one; they share the SQLite file and the gallery file.
"""

from __future__ import annotations

import csv
import io
import os
from datetime import date

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .service import EnrollmentError, System, decode_image

STATIC = os.path.join(os.path.dirname(__file__), "static")


class PersonIn(BaseModel):
    name: str
    department: str = ""
    role: str = "member"
    person_id: str | None = None
    shift_start: str | None = None
    shift_end: str | None = None


def create_app(system: System) -> FastAPI:
    app = FastAPI(title="faceattend", version="0.3.0")
    app.state.system = system
    key = system.cfg.api.api_key

    def auth(x_api_key: str | None = Header(default=None)):
        if key and x_api_key != key:
            raise HTTPException(401, "bad or missing X-API-Key")

    def parse_day(day: str | None) -> date | None:
        if not day:
            return None
        try:
            return date.fromisoformat(day)
        except ValueError:
            raise HTTPException(400, "day must be YYYY-MM-DD") from None

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as fh:
            return fh.read()

    @app.get("/api/health")
    def health():
        return {"ok": True, "enrolled": len(system.gallery), "people": len(system.store.list_people())}

    @app.get("/api/people", dependencies=[Depends(auth)])
    def people():
        rows = system.store.list_people()
        for r in rows:
            r["templates"] = system.gallery.count(r["id"])
        return rows

    @app.post("/api/people", dependencies=[Depends(auth)], status_code=201)
    def add_person(p: PersonIn):
        if p.person_id and system.store.get_person(p.person_id):
            raise HTTPException(409, "person_id already exists")
        pid = system.store.add_person(p.name, p.department, p.role, p.person_id, p.shift_start, p.shift_end)
        return system.store.get_person(pid)

    @app.delete("/api/people/{pid}", dependencies=[Depends(auth)])
    def remove_person(pid: str):
        if system.store.get_person(pid) is None:
            raise HTTPException(404, "not found")
        system.store.deactivate(pid)
        return {"removed_templates": system.unenroll(pid)}

    @app.post("/api/people/{pid}/enroll", dependencies=[Depends(auth)])
    async def enroll(pid: str, files: list[UploadFile] = File(...)):
        images = [decode_image(await f.read()) for f in files]
        try:
            return system.enroll(pid, images)
        except EnrollmentError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/identify", dependencies=[Depends(auth)])
    async def identify(file: UploadFile = File(...), mark: bool = Form(False), camera: str = Form("upload")):
        img = decode_image(await file.read())
        if img is None:
            raise HTTPException(400, "could not decode image")
        found = system.identify_image(img)
        if mark:
            for f in found:
                if f["person_id"]:
                    f["attendance"] = system.engine.record(f["person_id"], camera=camera, score=f["score"])
        return {"faces": found}

    @app.get("/api/attendance", dependencies=[Depends(auth)])
    def attendance(day: str | None = None):
        d = parse_day(day)
        return {"summary": system.engine.summary(d), "rows": system.engine.day_report(d)}

    @app.get("/api/attendance.csv", dependencies=[Depends(auth)])
    def attendance_csv(day: str | None = None):
        rows = system.engine.day_report(parse_day(day))
        buf = io.StringIO()
        cols = ["person_id", "name", "department", "status", "check_in", "check_out", "hours",
                "late_minutes", "early_leave"]
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        buf.seek(0)
        fname = f"attendance_{day or date.today().isoformat()}.csv"
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": f"attachment; filename={fname}"})

    @app.get("/api/events", dependencies=[Depends(auth)])
    def events(limit: int = 50):
        limit = max(1, min(limit, 500))
        return system.store.query(
            "SELECT e.id, e.person_id, p.name, e.ts, e.camera, e.score, e.snapshot FROM events e "
            "JOIN people p ON p.id = e.person_id ORDER BY e.id DESC LIMIT ?", (limit,))

    @app.get("/api/unknown", dependencies=[Depends(auth)])
    def unknown(limit: int = 50):
        return system.store.query("SELECT * FROM unknown_events ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),))

    @app.get("/api/history", dependencies=[Depends(auth)])
    def history(days: int = 14):
        days = max(1, min(days, 120))
        return system.store.query(
            "SELECT day, COUNT(*) AS present, SUM(status = 'late') AS late FROM attendance "
            "GROUP BY day ORDER BY day DESC LIMIT ?", (days,))

    @app.get("/api/snapshot/{event_id}", dependencies=[Depends(auth)])
    def snapshot(event_id: int):
        rows = system.store.query("SELECT snapshot FROM events WHERE id = ?", (event_id,))
        if not rows or not rows[0]["snapshot"] or not os.path.exists(rows[0]["snapshot"]):
            raise HTTPException(404, "no snapshot")
        return FileResponse(rows[0]["snapshot"], media_type="image/jpeg")

    return app
