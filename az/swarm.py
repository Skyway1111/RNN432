"""Local append-only research ledger. Run python -m az.swarm --help from the repo root."""
import argparse
import json
import os
import re
import secrets
import sqlite3
import subprocess
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEASE = 3600
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, at INTEGER NOT NULL, topic TEXT NOT NULL,
    kind TEXT NOT NULL, body TEXT NOT NULL, run TEXT, slot INTEGER, until INTEGER,
    sha TEXT, command TEXT, cost TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS topics ON events(topic) WHERE kind IN ('idea','known');
CREATE UNIQUE INDEX IF NOT EXISTS claims ON events(run) WHERE kind='claim';
CREATE UNIQUE INDEX IF NOT EXISTS plans ON events(run) WHERE kind='plan';
CREATE INDEX IF NOT EXISTS trail ON events(topic,id);
CREATE INDEX IF NOT EXISTS attempts ON events(run,id);
CREATE INDEX IF NOT EXISTS slots ON events(slot,until) WHERE until IS NOT NULL;
CREATE TRIGGER IF NOT EXISTS immutable BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER IF NOT EXISTS permanent BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE VIEW IF NOT EXISTS current AS
SELECT e.*, first.body AS question FROM events first
JOIN events e ON e.topic=first.topic AND e.id=(SELECT max(id) FROM events WHERE topic=first.topic)
WHERE first.kind IN ('idea','known');
"""


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def location():
    override = os.getenv("RNN432_DB")
    if override:
        require(Path(override).is_absolute(), "RNN432_DB needs an absolute path")
        return Path(override)
    return Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")) / "rnn432.sqlite3"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def write(db, a):
    db.execute("BEGIN IMMEDIATE")
    now = int(time.time())

    def append(topic, kind, body, run=None, slot=None, until=None, sha=None):
        db.execute("INSERT INTO events(at,topic,kind,body,run,slot,until,sha,command,cost) "
                   "VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (now, topic, kind, body, run, slot, until, sha, a.command, a.cost))

    def current(topic):
        return db.execute("SELECT * FROM current WHERE topic=?", (topic,)).fetchone()

    if a.action == "init":
        # Preserve event numbers referenced in the findings. Never mix independent ledgers.
        if not db.execute("SELECT 1 FROM events LIMIT 1").fetchone():
            with (ROOT / "swarm/seed.jsonl").open(encoding="utf-8") as f:
                db.executemany("""INSERT INTO events(id,at,topic,kind,body,run,slot,until,sha,command,cost)
                                  VALUES (:id,:at,:topic,:kind,:body,:run,:slot,:until,:sha,:command,:cost)""",
                               map(json.loads, f))
        return
    if a.action == "idea":
        require(re.fullmatch("[a-z0-9][a-z0-9-]{0,63}", a.topic), "use a short lowercase slug")
        require(not current(a.topic), "topic already exists")
        append(a.topic, "idea", a.body)
        return
    if a.action == "review":
        row = current(a.topic)
        require(row and row["kind"] in ("finish", "review", "known"), "no published result")
        append(a.topic, "review", a.body, row["run"], sha=git("rev-parse", "HEAD"))
        return
    if a.action == "claim":
        row = current(a.topic)
        require(row and (row["kind"] in ("idea", "release") or
                         row["until"] and row["until"] <= now), "topic unavailable")
        busy = db.execute("SELECT 1 FROM current WHERE slot=? AND until>?", (a.slot, now)).fetchone()
        require(not busy, "slot busy")
        run = secrets.token_hex(8)
        append(a.topic, "claim", row["question"], run, a.slot, now + LEASE, git("rev-parse", "HEAD"))
        return run

    row = db.execute("SELECT * FROM current WHERE run=? AND until>?", (a.run, now)).fetchone()
    require(row, "inactive or expired attempt, stop and contact the conductor")
    planned = db.execute("SELECT 1 FROM events WHERE run=? AND kind='plan'", (a.run,)).fetchone()
    sha = None
    until = now + LEASE
    if a.action == "plan":
        require(not planned, "prediction already registered")
    if a.action in ("release", "finish"):
        until = None
    if a.action == "finish":
        require(planned, "register a prediction before testing")
        sha = git("rev-parse", "HEAD")
        artifact = f"runs/{a.run}/result.txt"
        require(git("ls-tree", sha, "--", artifact).startswith("100644 blob") and
                int(git("cat-file", "-s", f"{sha}:{artifact}")) > 0,
                f"commit raw evidence at {artifact} first")
        require(not git("status", "--porcelain", "--untracked-files=all"), "commit the reproducible run first")
        # Keep the evidence reachable after a disposable worktree is removed.
        git("update-ref", f"refs/rnn432/{a.run}/{sha}", sha)
        a.body = f"{a.verdict} | {a.body}"
    append(row["topic"], a.action, a.body, a.run, row["slot"], until, sha)


def stamp(t):
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d %H:%MZ")


def result(db, topic, raw):
    row = db.execute("SELECT * FROM events WHERE topic=? AND kind='finish'", (topic,)).fetchone()
    require(row, f"No finished run for {topic}. See history {topic} for other evidence.")
    path = f"{row['sha']}:runs/{row['run']}/result.txt"
    if raw:
        subprocess.run(["git", "cat-file", "blob", path], cwd=ROOT, check=True)
        return
    plan = db.execute("SELECT id FROM events WHERE run=? AND kind='plan'", (row["run"],)).fetchone()
    print(f"{topic}   plan #{plan[0]}   result #{row['id']}")
    print(row["body"])
    print(f"\n{path}\n{row['command']}\n{row['cost']}")
    reviews = db.execute("SELECT id,body FROM events WHERE topic=? AND kind='review' ORDER BY id", (topic,)).fetchall()
    if reviews:
        print("\nReviews", " ".join(f"#{r['id']}" for r in reviews))
        for r in (reviews if len(reviews) < 3 else [reviews[0], reviews[-1]]):
            print(f"#{r['id']} {r['body']}")


def show(db, a):
    if a.action == "result":
        return result(db, a.topic, a.raw)
    if a.action == "event":
        for number in a.ids:
            r = db.execute("SELECT * FROM events WHERE id=?", (number,)).fetchone()
            require(r, f"No event #{number} in this ledger")
            print(f"#{number} {stamp(r['at'])} {r['topic']} {r['kind']}\n{r['body']}")
        return
    if a.action == "board":
        now = time.time()
        rows = db.execute("""SELECT c.*, p.body AS prediction FROM current c
                             LEFT JOIN events p ON c.until IS NOT NULL AND p.run=c.run AND p.kind='plan'
                             ORDER BY c.until IS NULL, c.kind!='finish',
                             CASE WHEN c.until IS NOT NULL THEN c.slot END, c.id""")
        for r in rows:
            kind = r["kind"]
            if r["until"]:
                kind = ("live" if r["until"] > now else "expired") + f' #{r["slot"]} {r["run"]} until {stamp(r["until"])}'
            elif kind == "release":
                kind = "open"
            elif kind == "review" and not a.all:
                continue
            print(f'{kind}  {r["topic"]}  {r["body"]}')
            if (r["until"] or r["kind"] == "release") and r["body"] != r["question"]:
                print("  ", r["question"])
            if r["prediction"] and r["kind"] != "plan":
                print("   prediction", r["prediction"])
        return
    if a.action == "history":
        rows = db.execute("SELECT * FROM events WHERE topic=? ORDER BY id", (a.topic,))
    else:
        rows = db.execute("SELECT * FROM events WHERE instr(lower(topic||' '||body),lower(?)) ORDER BY id", (a.text,))
    for r in rows:
        print(json.dumps(dict(r), ensure_ascii=False))


def nonempty(text):
    if not text.strip():
        raise argparse.ArgumentTypeError("empty field")
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(command=None, cost=None)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("path", "init", "board", "history", "event", "result", "search", "idea", "claim", "plan",
                   "note", "release", "finish", "review", "backup"):
        p = commands.add_parser(action)
        if action == "board":
            p.add_argument("--all", action="store_true", help="include reviewed results")
        if action == "event":
            p.add_argument("ids", nargs="+", type=int)
        if action == "result":
            p.add_argument("--raw", action="store_true", help="write the original result.txt from Git")
        if action in ("history", "idea", "claim", "review", "result"):
            p.add_argument("topic")
        if action == "claim":
            p.add_argument("slot", type=int, choices=range(1, 6))
        if action in ("plan", "note", "release", "finish"):
            p.add_argument("run")
        if action == "finish":
            p.add_argument("verdict", choices=("supported", "refuted", "mixed", "inconclusive"))
            p.add_argument("--command", type=nonempty, required=True)
            p.add_argument("--cost", type=nonempty, required=True)
        if action in ("idea", "plan", "note", "release", "finish", "review"):
            p.add_argument("body", type=nonempty)
        if action == "search":
            p.add_argument("text")
        if action == "backup":
            p.add_argument("destination", type=Path)
    a = parser.parse_args()
    path = location()
    if a.action == "path":
        print(path)
        return
    mode = "rwc" if a.action == "init" else "rw"
    reads = ("history", "search", "board", "result", "event")
    if a.action in (*reads, "backup"):
        mode = "ro"
    require(mode == "rwc" or path.is_file(), f"No ledger at {path}. Check RNN432_DB or run init as conductor.")
    with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        if a.action == "init":
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "COMMIT;")
        if a.action == "backup":
            a.destination.touch(exist_ok=False)
            with closing(sqlite3.connect(a.destination)) as dst:
                db.backup(dst)
        elif a.action in reads:
            show(db, a)
        else:
            with db:
                result = write(db, a)
            if result:
                print(result)
            if a.action == "init":
                print(path)


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
