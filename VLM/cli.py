#!/usr/bin/env python3
"""Local tools for a Codex session. Default server mode is strictly offline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="persistent local controller; defaults to offline")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--mode", choices=("offline", "live", "sim"), default="offline")
    serve.add_argument("--viewer", action="store_true", help="native snapshot viewer; sim only")
    serve.add_argument("--viewer-hz", type=float, default=20, help="desktop display refresh rate (default: 20 Hz)")
    report = commands.add_parser("report", help="export a closed run; no devices")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--output-root", type=Path, required=True)
    calibrate = commands.add_parser("calibrate", help="fit manually measured planar correspondences; no devices")
    calibrate.add_argument("--input", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    for name in ("observe", "state", "check", "move", "stop", "shutdown", "note", "receipt", "begin", "end", "locate", "unlock", "reset"):
        command = commands.add_parser(name)
        command.add_argument("--session", type=Path, required=True)
        if name in ("check", "move"):
            command.add_argument("--action", type=Path, required=True)
        if name == "move":
            command.add_argument("--check-token", required=True)
        if name == "receipt":
            command.add_argument("--request-id", required=True)
        if name == "note":
            command.add_argument("--text", required=True)
            command.add_argument("--category", default="observation")
            command.add_argument("--source", choices=("operator", "model"), default="operator")
        if name == "reset":
            command.add_argument("--start-id", required=True)
            command.add_argument("--seed", type=int, required=True)
        if name == "begin":
            command.add_argument("--kind", choices=("exploration", "evaluation"), required=True)
            command.add_argument("--start-id", required=True)
        if name == "end":
            command.add_argument("--result", type=Path, required=True, help="result JSON, including source and outcome")
        if name == "locate":
            command.add_argument("--observation-id", required=True)
            command.add_argument("--camera", choices=("top", "wrist"), required=True)
            command.add_argument("--plane", required=True)
            command.add_argument("--pixel", type=float, nargs=2, required=True)
        if name == "unlock":
            command.add_argument("--operator-confirmed", action="store_true", required=True)
            command.add_argument("--config-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from VLM.config import load
            from VLM.runtime import serve as run
            if not sys.platform.startswith("linux"):
                raise ValueError("the local IPC and live path are Linux-only")
            return run(load(args.config), args.config, args.mode, viewer=args.viewer, viewer_hz=args.viewer_hz)
        if args.command == "report":
            from VLM.report import generate
            result = generate(args.run, args.output_root)
        elif args.command == "calibrate":
            from VLM.calibration import fit
            result = fit(args.input, args.output)
        else:
            from VLM.runtime import request
            values = vars(args).copy()
            for key in ("command", "session"):
                values.pop(key)
            if args.command in ("check", "move"):
                values["action"] = json.loads(args.action.read_text())
            if args.command == "end":
                values = json.loads(args.result.read_text())
            result = request(args.session, args.command, values)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if result.get("ok", True) else 2
    except Exception as exc:
        print(json.dumps({"ok": False, "reason": f"{type(exc).__name__}:{exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
