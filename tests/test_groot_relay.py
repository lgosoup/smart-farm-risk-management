"""Offline protocol checks. Never edits the checkout or calls an AI service."""

import io
import json
import sqlite3
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import relay

sys.path.pop(0)


def test_turns(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "DB", tmp_path / "test.sqlite3")
    monkeypatch.setattr(relay, "BUS", tmp_path / "bus.md")
    monkeypatch.setattr(relay, "START_TASK", 1)
    head = "a"
    monkeypatch.setattr(
        relay,
        "git",
        lambda *args: {"branch": relay.BRANCH, "rev-parse": head}.get(args[0], ""),
    )

    def command(*args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["relay", *args]), redirect_stdout(output):
            relay.main()
        return output.getvalue().strip()

    assert command("status") == "NOT_STARTED"
    assert command("wait", "claude", "--seconds", "0") == "WAIT_TIMEOUT"
    command("start", "0", "begin")
    assert json.loads(command("wait", "claude"))["role"] == "claude"
    with pytest.raises(ValueError):
        command("submit", "1", "same head")
    head = "b"
    command("submit", "1", "first")
    assert json.loads(command("wait", "codex"))["head"] == "b"
    with pytest.raises(ValueError):
        command("approve", "1", "stale")
    with patch.object(sys, "stdin", io.StringIO('{"hook_event_name":"SessionStart"}')):
        assert (
            "codex"
            in json.loads(command("hook"))["hookSpecificOutput"]["additionalContext"]
        )
    command("revise", "2", "fix")
    head = "c"
    command("submit", "3", "fixed")
    command("pause", "4", "pause")
    assert json.loads(command("wait", "claude"))["role"] == "paused-codex"
    command("resume", "5", "resume")
    assert json.loads(command("approve", "6", "ok"))["task"] == 2
    bus = relay.BUS.read_text(encoding="utf-8")
    assert "02단계 / 담당 `claude` / seq 7" in bus
    assert bus.index("## 7. ") < bus.index("## 3. ") < bus.index("## 1. ") and "\nfix\n" in bus
    with sqlite3.connect(relay.DB) as db:
        db.row_factory = sqlite3.Row
        for task in range(2, 11):
            seq = relay.state(db)["seq"]
            relay.change(db, "submit", seq, "work", str(task), True)
            end = relay.change(db, "approve", seq + 1, "ok", str(task), True)
        assert end["role"] == "done"
        with pytest.raises(ValueError):
            relay.change(db, "start", end["seq"], "restart", "10", True)
        db.rollback()
        with pytest.raises(ValueError):
            relay.change(db, "extend", end["seq"], "dirty", "plan", False)
        db.rollback()
        extension = relay.change(db, "extend", end["seq"], "next", "plan", True)
        assert (extension["task"], extension["role"], extension["base"]) == (11, "claude", "plan")
        for task in range(11, 21):
            seq = relay.state(db)["seq"]
            relay.change(db, "submit", seq, "work", str(task), True)
            end = relay.change(db, "approve", seq + 1, "ok", str(task), True)
        assert (end["task"], end["role"]) == (20, "done")
        assert relay.change(db, "extend", end["seq"], "next", "plan2", True)["task"] == 21
        for task in range(21, relay.MILESTONES[-1] + 1):
            seq = relay.state(db)["seq"]
            relay.change(db, "submit", seq, "work", str(task), True)
            end = relay.change(db, "approve", seq + 1, "ok", str(task), True)
        assert (end["task"], end["role"]) == (relay.MILESTONES[-1], "done")
        with pytest.raises(ValueError):
            relay.change(db, "extend", end["seq"], "again", "20", True)


def test_waiter_receives_handoff(tmp_path):
    import shutil
    import subprocess
    import time

    script = tmp_path / "tools" / "relay.py"
    script.parent.mkdir()
    shutil.copyfile(relay.__file__, script)
    dbfile = tmp_path / ".groot-local" / "turns.sqlite3"
    with subprocess.Popen(
        [sys.executable, str(script), "wait", "codex", "--seconds", "12"],
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        for _ in range(100):
            if dbfile.exists() and dbfile.stat().st_size:
                break
            time.sleep(0.05)
        with sqlite3.connect(dbfile) as db:
            db.row_factory = sqlite3.Row
            assert relay.change(db, "start", 0, "go", "a", True)["task"] == 21
            for n in range(3):
                row = relay.change(db, "submit", 2 * n + 1, "ready", str(n), True)
                if n == 0:
                    assert json.loads(proc.communicate(timeout=15)[0])["seq"] == 2
                row = relay.change(db, "revise", 2 * n + 2, "fix", str(n), True)
            assert row["role"] == "paused-claude"
