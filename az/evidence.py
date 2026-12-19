"""Read original study measurements from a full clone, independent of the live ledger."""

import io
import json
import subprocess
from functools import cache

import numpy as np

from az.swarm import ROOT


@cache
def studies():
    with (ROOT / "swarm/seed.jsonl").open(encoding="utf-8") as stream:
        return {e["topic"]: f"{e['sha']}:runs/{e['run']}/" for e in map(json.loads, stream) if e["kind"] == "finish"}


def blob(topic, filename):
    return subprocess.check_output(["git", "cat-file", "blob", studies()[topic] + filename], cwd=ROOT)


def arrays(topic, stem):
    return np.load(io.BytesIO(blob(topic, stem + ".npz")))
