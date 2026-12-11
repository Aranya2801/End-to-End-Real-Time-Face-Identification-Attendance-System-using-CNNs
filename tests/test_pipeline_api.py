import cv2
from fastapi.testclient import TestClient

from conftest import FakeDetector, FakeEmbedder, square_frame
from faceattend.api import create_app
from faceattend.config import load_config
from faceattend.service import System

RED, GREEN, BLUE = (0, 0, 220), (0, 200, 0), (210, 40, 40)


def make_system(cfg):
    return System(cfg, detector=FakeDetector(), embedder=FakeEmbedder())


def test_track_needs_min_frames_and_reports_once(cfg):
    s = make_system(cfg)
    s.store.add_person("Red", person_id="red")
    s.enroll("red", [square_frame([(RED, (100, 60, 80))])])
    pipe = s.make_pipeline("door")
    events = []
    for k in range(10):
        frame = square_frame([(RED, (100 + 2 * k, 60, 80)), (GREEN, (10, 10, 60))])
        res = pipe.process(frame)
        events += [r.person_id for r in res if r.new_event]
        states = {r.person_id or r.state for r in res}
        if k < cfg.tracking.min_frames - 1:
            assert "red" not in states
    assert events == ["red"]
    rows = s.store.query("SELECT * FROM attendance")
    assert len(rows) == 1 and rows[0]["person_id"] == "red"
    # the green square is a stranger and gets logged as unknown once it has been seen long enough
    assert len(s.store.query("SELECT * FROM unknown_events")) == 1


def test_enrollment_rejects_frames_with_two_faces(cfg):
    s = make_system(cfg)
    s.store.add_person("Red", person_id="red")
    two = square_frame([(RED, (10, 10, 80)), (BLUE, (150, 10, 80))])
    one = square_frame([(RED, (10, 10, 80))])
    res = s.enroll("red", [two, one])
    assert res["added"] == 1 and any("more than one face" in w for w in res["warnings"])


def test_api_flow(cfg):
    s = make_system(cfg)
    client = TestClient(create_app(s))
    assert client.get("/api/health").json()["ok"]

    p = client.post("/api/people", json={"name": "Blue Person", "person_id": "b1", "department": "IT"})
    assert p.status_code == 201
    assert client.post("/api/people", json={"name": "dup", "person_id": "b1"}).status_code == 409

    ok, jpg = cv2.imencode(".png", square_frame([(BLUE, (60, 40, 90))]))
    r = client.post("/api/people/b1/enroll", files=[("files", ("a.png", jpg.tobytes(), "image/png"))])
    assert r.status_code == 200 and r.json()["added"] == 1

    r = client.post("/api/identify", files={"file": ("q.png", jpg.tobytes(), "image/png")}, data={"mark": "true"})
    faces = r.json()["faces"]
    assert faces[0]["person_id"] == "b1" and faces[0]["attendance"]["status"] in ("present", "late", "off_day")

    att = client.get("/api/attendance").json()
    assert any(row["person_id"] == "b1" and row["check_in"] for row in att["rows"])
    csv = client.get("/api/attendance.csv").text
    assert "Blue Person" in csv.splitlines()[1]
    assert client.get("/api/events").json()[0]["person_id"] == "b1"
    assert client.get("/api/attendance?day=bad").status_code == 400
    assert client.delete("/api/people/b1").json()["removed_templates"] == 1


def test_api_key(cfg):
    cfg.api.api_key = "s3cret"
    client = TestClient(create_app(make_system(cfg)))
    assert client.get("/api/people").status_code == 401
    assert client.get("/api/people", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_config_env_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("recognition:\n  threshold: 0.4\n")
    cfg = load_config(str(p), environ={"FA_ATTENDANCE__GRACE_MINUTES": "5", "FA_LIVENESS__ENABLED": "true"})
    assert cfg.recognition.threshold == 0.4
    assert cfg.attendance.grace_minutes == 5 and cfg.liveness.enabled is True
