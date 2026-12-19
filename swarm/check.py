"""Exercise the public CLI against a disposable repository with five concurrent writers."""
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def check(root):
    path = root / "live.db"
    repo = root / "trial"
    for name in ("az/swarm.py", "swarm/seed.jsonl"):
        (repo / name).parent.mkdir(parents=True)
        shutil.copyfile(name, repo / name)
    env = dict(os.environ, RNN432_DB=str(path), PYTHONPATH=str(repo))
    git = ["git", "-C", repo, "-c", "user.name=Trial", "-c", "user.email=test@example.org"]
    (repo / ".gitignore").write_text("__pycache__/")
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    script = (sys.executable, "-m", "az.swarm")

    def invoke(args):
        return subprocess.run([*script, *args], check=False, cwd=repo, env=env, capture_output=True, text=True)

    def call(*args, ok=True):
        p = invoke(args)
        assert (p.returncode == 0) == ok, (args, p.stdout, p.stderr)
        return p.stdout.strip()

    def race(*args):
        p = invoke(args)
        assert not p.returncode or p.stderr.strip() in ("topic unavailable", "slot busy"), p.stderr
        return p.stdout.strip()

    with ThreadPoolExecutor(5) as pool:
        assert set(pool.map(lambda _: call("init"), range(5))) == {str(path)}
        assert "#1 " in call("event", "1")
        assert "tiny-basins" in call("result", "tiny-basins")
        topics = [f"test-slot-{j}" for j in range(5)]
        for topic in topics:
            call("idea", topic, "trial")
        call("init")
        runs = list(pool.map(lambda i: race("claim", topics[0], str(i)), range(1, 6)))
        assert sum(map(bool, runs)) == 1
        old = next(filter(bool, runs))
        call("release", old, "retry")
        runs = list(pool.map(lambda topic: race("claim", topic, "1"), topics))
        assert sum(map(bool, runs)) == 1
        call("release", next(filter(bool, runs)), "retry")
        runs = list(pool.map(lambda i: call("claim", topics[i], str(i + 1)), range(5)))
        list(pool.map(lambda run: call("plan", run, "prediction"), runs))
        list(pool.map(lambda run: call("note", run, "observations"), runs))
    board = call("board")
    assert board.count("live #") == board.count("prediction prediction") == 5
    call("note", old, "late", ok=False)
    call("plan", runs[0], "post hoc", ok=False)
    call("backup", root / "copy.db")
    call("backup", root / "copy.db", ok=False)
    with sqlite3.connect(path) as db, sqlite3.connect(root / "copy.db") as backup:
        db.row_factory = sqlite3.Row
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == backup.execute(
            "SELECT count(*) FROM events").fetchone()[0]
        for stmt in ("DELETE FROM events", "UPDATE events SET body='oops'"):
            try:
                db.execute(stmt)
            except sqlite3.IntegrityError:
                db.rollback()
            else:
                raise AssertionError(stmt)
        latest = db.execute("SELECT max(until) FROM events").fetchone()[0]
    future = f"import time, runpy; time.time = lambda: {latest}; runpy.run_module('az.swarm', run_name='__main__')"
    script = (sys.executable, "-c", future)
    call("note", runs[0], "expired", ok=False)
    new = call("claim", topics[0], "1")
    call("note", runs[0], "too late", ok=False)
    call("release", runs[0], "undo new work", ok=False)
    call("plan", new, "prediction", ok=True)
    call("finish", new, "supported", "no evidence", "--command", "test", "--cost", "1s", ok=False)
    call("release", new, "retry")
    new = call("claim", topics[0], "1")
    raw = repo / "runs" / new / "result.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("raw evidence")
    subprocess.run([*git, "add", "runs"], check=True)
    subprocess.run([*git, "commit", "-qm", "trial"], check=True)
    finish = ("finish", new, "refuted", "negative", "--command", "example", "--cost", "1s")
    call(*finish, ok=False)
    call("plan", new, "prediction")
    call(*finish)
    call(*finish, ok=False)
    call("review", topics[0], "independent check")
    call("claim", topics[0], "1", ok=False)
    result = call("result", topics[0])
    assert "negative" in result and "independent check" in result
    assert call("result", topics[0], "--raw") == "raw evidence"
    call("result", topics[1], ok=False)
    assert "negative" in call("history", topics[0])
    assert "independent check" in call("search", "independent")
    assert new in subprocess.check_output([*git, "show-ref"], text=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
    print("ok  five writers, exclusion, expiry, stale writes, immutability, backup, publication and review")
