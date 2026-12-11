"""Camera reading and the live recognition loop.

Frames are read in a background thread that only keeps the newest frame.
If recognition is slower than the camera, old frames are dropped instead
of piling up, so the overlay never lags several seconds behind reality.
RTSP streams that drop are reopened with a backoff.
"""

from __future__ import annotations

import logging
import threading
import time

import cv2

from .pipeline import draw

log = logging.getLogger(__name__)


def parse_source(src: str):
    return int(src) if src.isdigit() else src


class LatestFrameReader:
    def __init__(self, source, width: int | None = None, height: int | None = None):
        self.source = parse_source(str(source))
        self.width, self.height = width, height
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self.finished = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return cap

    def _run(self):
        is_file = isinstance(self.source, str) and not self.source.startswith(("rtsp://", "http://", "https://"))
        delay = 1.0
        cap = self._open()
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    self.finished = True
                    break
                log.warning("camera %s: read failed, reconnecting in %.0fs", self.source, delay)
                cap.release()
                time.sleep(delay)
                delay = min(delay * 2, 30)
                cap = self._open()
                continue
            delay = 1.0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
            if is_file:
                # for video files read at roughly real speed, otherwise everything is skipped
                time.sleep(1 / 30)
        cap.release()
        with self._cond:
            self._cond.notify_all()

    def start(self):
        self._thread.start()
        return self

    def read(self, last_seq: int, timeout: float = 2.0):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self.finished or self._stop.is_set(), timeout)
            return self._seq, (None if self._seq == last_seq else self._frame)

    def stop(self):
        self._stop.set()


def run_camera(system, source: str, name: str, show: bool = False, every: int = 1,
               max_frames: int | None = None, stop: threading.Event | None = None):
    pipe = system.make_pipeline(name)
    reader = LatestFrameReader(source).start()
    names = {p["id"]: p["name"] for p in system.store.list_people()}
    seq, n = 0, 0
    stop = stop or threading.Event()
    log.info("camera %s started on %s", name, source)
    try:
        while not stop.is_set():
            seq, frame = reader.read(seq)
            if frame is None:
                if reader.finished:
                    break
                continue
            n += 1
            if every > 1 and n % every:
                continue
            with system.infer_lock:
                results = pipe.process(frame)
            if any(r.new_event for r in results):
                names = {p["id"]: p["name"] for p in system.store.list_people()}
            if show:
                cv2.imshow(f"faceattend - {name}", draw(frame, results, names, pipe.stats))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if max_frames and n >= max_frames:
                break
    finally:
        reader.stop()
        if show:
            cv2.destroyAllWindows()
    log.info("camera %s stopped after %d frames", name, n)
    return pipe.stats
