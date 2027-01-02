"""Run a local robot script using the same recorder as the live Agent."""

import argparse
import json
import re
from pathlib import Path

from robocare import acceleration

from .agent.serialization import read_json

MOTION_OPS = frozenset("base_velocity joints gripper home submit set_posture set_base_height set_torso_rpy".split())
ROBOT_OPS = MOTION_OPS.union(
    "state capabilities camera_info job stop wait_events action_batch estop cancel ik ft tare set_base_acceleration".split()
)
TOOLS = ("robot", "wait", "report", "done")


def check_call(tool, args):
    """Only allow the non-rendering local tool subset. Episode still checks each tool's own schema."""
    if tool not in TOOLS or not isinstance(args, dict) or "cameras" in args:
        raise ValueError(f"Unsupported recording call: {tool!r}")
    json.dumps(args, allow_nan=False)
    if tool == "done" and "outcome" not in args:
        raise ValueError("done needs an outcome: completed, blocked or unsafe")
    if tool != "robot":
        return
    op, data = args.get("op"), args.get("data")
    if not isinstance(op, str) or op not in ROBOT_OPS or not isinstance(data, dict):
        raise ValueError("Expected a supported robot op and a data object")
    if op == "action_batch":
        items = data.get("actions")
        if not isinstance(items, list) or not items:
            raise ValueError("Expected a nonempty list of robot actions")
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("op"), str)
                or item["op"] not in MOTION_OPS
                or not isinstance(item.get("data", {}), dict)
                or "cameras" in item
            ):
                raise ValueError("Unsupported batched robot action")


class _Script:
    def __init__(self, rows):
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty JSON array of tool calls")
        for row in rows:
            if not isinstance(row, dict) or set(row) not in ({"tool"}, {"tool", "args"}):
                raise ValueError("Each script entry needs tool and optional args")
            check_call(row["tool"], row.get("args", {}))
        self.rows = rows

    def run(self, client):
        client.hello()
        for row in self.rows:
            if client.call(row["tool"], row.get("args", {})).get("finished"):
                return
        client.bye("script_end")


def _opening(task, episode):
    from robocare import catalog

    for row in catalog.requests():
        path = catalog.ROOT / Path(row["file"]).parent
        if str(task).upper() == row["id"] or Path(task).absolute() == path:
            if episode is None:
                episode = row["ordinal"]
            if type(episode) is not int or not 0 <= episode < row["starts"]:
                raise ValueError(f"Opening outside the recorded range for {row['id']}")
            return str(path), episode
    raise ValueError("Expected a released development request ID or task directory")


def record_inproc(
    task_dir, robot_agent, episode=None, *, runs_root, run_id=None, scene_options=None, engine=None, debug=False
):
    from . import runner

    if run_id is not None and (
        not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id)
    ):
        raise ValueError("run_id must be a single directory name")
    if not runs_root or not callable(getattr(robot_agent, "run", None)):
        raise ValueError("Expected a runs directory and trusted local agent")
    options = dict(scene_options or {})
    acceleration.pool_helpers(options.setdefault("threads", acceleration.SUITE_THREADS))
    if options.keys() - {"threads", "full_home"} or type(options.get("full_home", True)) is not bool:
        raise ValueError("Expected only threads and/or full_home (boolean)")
    task, episode = _opening(task_dir, episode)
    return runner.run_inproc(
        task,
        robot_agent,
        episode=episode,
        runs_root=runs_root,
        run_id=run_id,
        scene_options=options,
        debug=debug,
        engine=engine,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record", allow_abbrev=False)
    record.add_argument("task")
    record.add_argument("--runs", required=True)
    record.add_argument("--run-id")
    record.add_argument("--script", required=True)
    record.add_argument("--single-room", action="store_true", help="Use standalone rooms for S requests")
    acceleration.add_thread_option(record)
    record.add_argument("--episode", type=int)
    record.add_argument("--debug", action="store_true")
    record.add_argument("--engine", choices=acceleration.ENGINES)
    sub.add_parser("review", allow_abbrev=False).add_argument("run_dir")
    args = parser.parse_args(argv)
    try:
        if args.command == "review":
            from .review import inspect

            result = inspect(args.run_dir)
        else:
            agent = _Script(read_json(args.script))
            options = {"threads": args.threads}
            if args.single_room:
                options["full_home"] = False
            receipt, _, folder = record_inproc(
                args.task,
                agent,
                args.episode,
                runs_root=args.runs,
                debug=args.debug,
                run_id=args.run_id,
                scene_options=options,
                engine=args.engine,
            )
            result = dict(run_dir=folder, **receipt)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
