"""Report from committed arrays, or rebuild in a private temporary directory."""
import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent


def call(name, *args):
    subprocess.run([sys.executable, str(HERE/name), *map(str, args)], check=True)


def compare(original, replay):
    with np.load(original) as a, np.load(replay) as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        print(original.name, "bitwise replay", len(a.files), "arrays")


def recreate(tmp, full):
    dev = tmp/"dev.npz"
    call("experiment.py", "screen", dev, 260000, 260256)
    call("check.py", dev)
    call("audit.py", dev)
    if full:
        call("experiment.py", "screen", tmp/"screen.npz", 886000, 902384)
        source = tmp/"screen.npz"
        n = len(np.load(source)["meta"])
    else:
        n, source = 4, dev
    cuts = tmp/"cuts.npz"
    call("forecast.py", cuts, source, "--limit", n)
    call("resolve.py", cuts, tmp/"resolved.npz")
    call("terminal.py", cuts, tmp/"resolved.npz", tmp/"terminal.npz")
    blocks = []
    for start in range(0, n, 64):
        blocks.append(tmp/f"main{start}.npz")
        call("experiment.py", "train", cuts, start, min(n, start+64), "--dest", blocks[-1])
    call("experiment.py", "repeat", cuts, 0, 8 if full else 1, "--dest", tmp/"repeat.npz")
    call("experiment.py", "alt", cuts, 0, 64 if full else 1, "--dest", tmp/"alt.npz")
    main = tmp/"evidence.npz"
    call("pack.py", main, cuts, *blocks, "--repeat", tmp/"repeat.npz", "--alt", tmp/"alt.npz")
    call("report.py", main)
    call("transfer.py", cuts, tmp/"tr.npz", 0, 128 if full else 1, "--check")
    if not full:
        call("long.py", main, tmp/"pilot.npz", 1, "--pilot")
        call("diagnose.py", main, tmp/"terminal.npz", tmp/"diagnostics.npz", "--n", 2, "--pilot")
        return
    compare(HERE/main.name, main)
    short, long = tmp/"short.npz", tmp/"long.npz"
    call("long.py", main, short, 128)
    aux = tmp/"supplement.npz"
    with np.load(HERE/aux.name) as expected:
        n_long = len(expected["full_indices"])
    call("long.py", main, long, n_long, "--resume", short)
    call("supplement.py", main, aux, tmp/"resolved.npz", tmp/"terminal.npz", short, long, tmp/"tr.npz")
    compare(HERE/aux.name, aux)
    diag = tmp/"diagnostics.npz"
    with np.load(HERE/diag.name) as expected:
        count = len(expected["sampled"])
    call("diagnose.py", main, aux, diag, "--n", count)
    compare(HERE/diag.name, diag)
    follow = tmp/"followup.npz"
    with np.load(HERE/follow.name) as expected:
        count = len(expected["sim"])
    call("followup.py", tmp, follow, count)
    compare(HERE/follow.name, follow)


def archived():
    from pack import sectors
    from recount import recount
    from report import report
    from supplement import summary
    from diagnose import report as diagnosis
    from followup import compare as verify_noise

    main = HERE/"evidence.npz"
    recount(main)
    z = dict(np.load(main))
    extra = dict(np.load(HERE/"supplement.npz"))
    np.testing.assert_array_equal(sectors(z["final"]), z["sectors"])
    np.testing.assert_array_equal(sectors(z["alt"]), z["alt_sectors"])
    for name in ["tr_warm", "short_checkpoints", "full_checkpoints"]:
        sectors(extra[name])
    report(z)
    summary(z, extra)
    diag = dict(np.load(HERE/"diagnostics.npz"))
    sectors(diag["future"])
    diagnosis(z, extra, diag)
    verify_noise(z, diag, dict(np.load(HERE/"followup.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Rebuild training and compare all archives.")
    mode.add_argument("--pilot", action="store_true", help="Four development starts from screen through controls.")
    args = parser.parse_args()
    if args.full or args.pilot:
        with TemporaryDirectory() as d:
            recreate(Path(d), args.full)
    else:
        archived()
