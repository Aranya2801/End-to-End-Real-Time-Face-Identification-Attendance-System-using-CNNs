"""Command line entry point: python -m faceattend <command> ...

  add-person   create a person record
  enroll       add face photos for a person (folder or files)
  enroll-dir   bulk enroll from data/people/<id>/*.jpg (folder name = id)
  run          live recognition on one or more cameras / video files
  serve        API + dashboard (optionally with cameras in the same process)
  identify     identify faces in a single image
  report       print a day's attendance
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import threading
from datetime import date

import cv2

from .config import load_config

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _images(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(IMG_EXT))
        else:
            out.append(p)
    return out


def _system(args):
    from .service import System
    return System(load_config(args.config))


def cmd_add_person(args):
    s = _system(args)
    pid = s.store.add_person(args.name, args.department, args.role, args.id)
    print(pid)


def cmd_enroll(args):
    s = _system(args)
    files = _images(args.images)
    res = s.enroll(args.person_id, [cv2.imread(f) for f in files])
    print(json.dumps(res, indent=2))


def cmd_enroll_dir(args):
    s = _system(args)
    for folder in sorted(glob.glob(os.path.join(args.root, "*"))):
        if not os.path.isdir(folder):
            continue
        pid = os.path.basename(folder)
        name = pid.replace("_", " ").title()
        if s.store.get_person(pid) is None:
            s.store.add_person(name, args.department, person_id=pid)
        elif s.gallery.count(pid) and not args.append:
            print(f"{pid}: already enrolled, skipping (use --append to add photos)")
            continue
        files = _images([folder])
        try:
            res = s.enroll(pid, [cv2.imread(f) for f in files])
            print(f"{pid}: {res['added']}/{len(files)} photos used", *res["warnings"], sep="\n  ")
        except ValueError as exc:
            print(f"{pid}: FAILED - {exc}")


def _start_cameras(system, sources, names, show, every, stop):
    from .camera import run_camera
    threads = []
    for i, src in enumerate(sources):
        name = names[i] if names and i < len(names) else f"cam{i}"
        t = threading.Thread(target=run_camera, args=(system, src, name, show and i == 0, every),
                             kwargs={"stop": stop}, daemon=True)
        t.start()
        threads.append(t)
    return threads


def cmd_run(args):
    s = _system(args)
    if len(s.gallery) == 0:
        print("warning: nobody is enrolled yet, every face will show as unknown", file=sys.stderr)
    stop = threading.Event()
    if len(args.source) == 1:
        from .camera import run_camera
        stats = run_camera(s, args.source[0], (args.name or ["cam0"])[0], args.show, args.every, args.max_frames)
        if stats.timings:
            print(f"mean frame time {sum(stats.timings) / len(stats.timings):.1f} ms")
        return
    threads = _start_cameras(s, args.source, args.name, args.show, args.every, stop)
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        stop.set()


def cmd_serve(args):
    import uvicorn

    from .api import create_app
    s = _system(args)
    stop = threading.Event()
    if args.camera:
        _start_cameras(s, args.camera, None, False, args.every, stop)
    try:
        uvicorn.run(create_app(s), host=args.host or s.cfg.api.host, port=args.port or s.cfg.api.port)
    finally:
        stop.set()


def cmd_identify(args):
    s = _system(args)
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"cannot read {args.image}")
    print(json.dumps(s.identify_image(img), indent=2))


def cmd_report(args):
    s = _system(args)
    d = date.fromisoformat(args.day) if args.day else None
    rows = s.engine.day_report(d)
    print(f"{'name':24} {'status':9} {'in':6} {'out':6} hours")
    for r in rows:
        cin = r["check_in"][11:16] if r["check_in"] else "-"
        cout = r["check_out"][11:16] if r["check_out"] else "-"
        flag = " (left early)" if r["early_leave"] else ""
        print(f"{r['name'][:24]:24} {r['status']:9} {cin:6} {cout:6} {r['hours']}{flag}")
    print(json.dumps(s.engine.summary(d)))


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="faceattend")
    ap.add_argument("-c", "--config", default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add-person")
    p.add_argument("name")
    p.add_argument("--id")
    p.add_argument("--department", default="")
    p.add_argument("--role", default="member")
    p.set_defaults(fn=cmd_add_person)

    p = sub.add_parser("enroll")
    p.add_argument("person_id")
    p.add_argument("images", nargs="+")
    p.set_defaults(fn=cmd_enroll)

    p = sub.add_parser("enroll-dir")
    p.add_argument("root")
    p.add_argument("--department", default="")
    p.add_argument("--append", action="store_true")
    p.set_defaults(fn=cmd_enroll_dir)

    p = sub.add_parser("run")
    p.add_argument("--source", nargs="+", default=["0"], help="webcam index, video file or rtsp:// url")
    p.add_argument("--name", nargs="+")
    p.add_argument("--show", action="store_true", help="open a preview window (first camera only)")
    p.add_argument("--every", type=int, default=1, help="process every n-th frame")
    p.add_argument("--max-frames", type=int)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("serve")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--camera", nargs="*", help="also run these camera sources in this process")
    p.add_argument("--every", type=int, default=1)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("identify")
    p.add_argument("image")
    p.set_defaults(fn=cmd_identify)

    p = sub.add_parser("report")
    p.add_argument("--day")
    p.set_defaults(fn=cmd_report)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.fn(args)


if __name__ == "__main__":
    main()
