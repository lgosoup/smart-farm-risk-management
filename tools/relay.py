"""Local turn queue. No API calls, Git writes or execution of message text."""

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / ".groot-local" / "turns.sqlite3"
BRANCH = "feature/groot-netzero-2023"
MILESTONES = (10, 20)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def state(db):
    return db.execute("SELECT * FROM turns ORDER BY seq DESC LIMIT 1").fetchone()


def change(db, action, seq, note, head, clean):
    db.execute("BEGIN IMMEDIATE")
    row = state(db)
    if (row["seq"] if row else 0) != seq:
        raise ValueError("Stale revision. Read status again.")
    if not note.strip() or len(note) > 1600:
        raise ValueError("Provide a handoff note of 1-1600 characters.")
    if not row:
        if action != "start" or not clean:
            raise ValueError("Start with clean tracked files.")
        task, role, base, retries = 1, "claude", head, 0
    else:
        task, role, base, retries = (
            row[k] for k in ("task", "role", "base", "retries")
        )
        if role == "done":
            if action != "extend" or task != MILESTONES[0] or not clean:
                raise ValueError("Roadmap complete or tracked changes pending.")
            task, role, base, retries = task + 1, "claude", head, 0
        elif action == "pause" and not role.startswith("paused"):
            role = "paused-" + role
        elif action == "resume" and role.startswith("paused-"):
            if head != row["head"]:
                raise ValueError("Verify paused HEAD before resuming.")
            role = role[7:]
            retries = 0
        elif action == "submit" and role == "claude":
            if not clean or head == row["head"] or head == base:
                raise ValueError("Submit a new local commit and clean tracked files.")
            role = "codex"
        elif action in ("approve", "revise") and role == "codex":
            if not clean or head != row["head"]:
                raise ValueError("Review no longer matches HEAD.")
            if action == "approve":
                role = "done" if task in MILESTONES else "claude"
                if role != "done":
                    task += 1
                retries, base = 0, head
            else:
                retries += 1
                role = "paused-claude" if retries >= 3 else "claude"
        else:
            raise ValueError("Invalid transition. Read status and the shared guide.")
    db.execute(
        "INSERT INTO turns VALUES(?,?,?,?,?,?,?,?,datetime('now'))",
        (seq + 1, task, role, base, head, retries, action, note),
    )
    db.commit()
    return state(db)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "status",
            "history",
            "wait",
            "start",
            "extend",
            "submit",
            "approve",
            "revise",
            "pause",
            "resume",
            "hook",
        ],
    )
    p.add_argument("arg", nargs="?")
    p.add_argument("note", nargs="?")
    p.add_argument("--seconds", type=int, default=300)
    args = p.parse_args()
    act = args.action
    if act == "hook":
        event = json.load(sys.stdin)
        if not DB.exists() or event.get("hook_event_name") != "SessionStart":
            print("{}")
            return
        with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            row = state(db)
        if not row:
            print("{}")
            return
        msg = f"GROOT {row['task']:02d} / {row['role']} / seq {row['seq']}. See docs/AGENT_HANDOFF.md. Only join if assigned."
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": msg,
                    }
                }
            )
        )
        return
    if act in ("status", "history") and not DB.exists():
        print("NOT_STARTED")
        return
    if act == "wait" and args.arg not in ("codex", "claude"):
        p.error("wait requires codex or claude")
    DB.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB, timeout=10) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS turns(
            seq INTEGER PRIMARY KEY, task INTEGER, role TEXT, base TEXT,
            head TEXT, retries INTEGER, action TEXT, note TEXT, utc TEXT)""")
        row = state(db)
        if act == "history":
            for item in db.execute("SELECT * FROM turns ORDER BY seq"):
                print(json.dumps(dict(item), ensure_ascii=False))
            return
        if act == "wait":
            end = time.monotonic() + args.seconds
            while not row or row["role"] not in (
                args.arg,
                "done",
                "paused-claude",
                "paused-codex",
            ):
                if time.monotonic() >= end:
                    print("WAIT_TIMEOUT")
                    return
                time.sleep(3)
                row = state(db)
        elif act != "status":
            if git("branch", "--show-current") != BRANCH:
                p.error("Unexpected branch")
            head = git("rev-parse", "HEAD")
            clean = not git("status", "--porcelain", "--untracked-files=no")
            if act in ("submit", "extend") and row:
                git("merge-base", "--is-ancestor", row["head"], head)
            row = change(db, act, int(args.arg or "-1"), args.note or "", head, clean)
        print(json.dumps(dict(row), ensure_ascii=False) if row else "NOT_STARTED")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        if "hook" in sys.argv[1:2]:
            print("{}")
        else:
            sys.exit(str(error))
