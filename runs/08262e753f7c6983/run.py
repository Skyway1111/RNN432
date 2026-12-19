"""Reproduce in stages or run all phases. See result.txt for the recorded environment."""

import argparse
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch
from learn import (
    FIRST,
    LENGTHS,
    SOBOL,
    WIDTHS,
    add_teachers,
    arms,
    batch_forecast,
    benchmark,
    digest,
    flat,
    grid,
    initialize,
    key,
    predict,
    rollout,
    smoke,
    stack,
    train,
)
from measure import MAIN, ROWS, score_seed

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("XDG_CACHE_HOME", "/tmp")) / HERE.name


def pilot(seed):
    c = process_time()
    rollout(seed, 3, limit=2)
    periods = benchmark(seed)
    f = process_time()
    pred = {}
    for n in LENGTHS:
        grid.cache_clear()
        add_teachers(n)
        pred.update(predict(seed, n))
    ptime = process_time() - f
    grid.cache_clear()
    paths = {
        key(d, n, a): np.repeat(flat(initialize(seed, (d, n)))[None], 6, axis=0)
        for n in LENGTHS
        for d in WIDTHS
        for a in arms(n)
    }
    t = process_time()
    score_seed((paths, pred, MAIN + 100, ROWS))
    score_seed((paths, pred, MAIN + 110, ROWS))
    return (periods, ptime, process_time() - t, process_time() - c, resource.getrusage(0).ru_maxrss)


def parallel(f, jobs):
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as pool:
        yield from pool.map(f, jobs)


def save(path, rows):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **rows)
    temp.replace(path)


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def single(data, i):
    return {name: x[i] for name, x in data.items()}


def train_one(seed):
    t = process_time()
    weights = train(seed)
    save(CACHE / f"{seed}.npz", weights)
    return seed, digest(weights), process_time() - t, resource.getrusage(0).ru_maxrss


def project_job(args):
    from controls import project

    return project(*args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=(
            "pilot",
            "predict",
            "controls",
            "train",
            "repeat",
            "pack",
            "score",
            "saved",
            "check",
            "report",
            "extra",
            "rates",
            "all",
        ),
        nargs="?",
        default="all",
    )
    parser.add_argument("--count", type=int, default=44)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--rates", type=int, default=8)
    parser.add_argument("--horizon", type=int, choices=(2048, 4096), default=4096)
    args = parser.parse_args()
    phase = args.phase
    count = args.count
    seeds = range(FIRST, FIRST + count)
    if os.environ["CUDA_VISIBLE_DEVICES"] != "" or os.environ["OPENBLAS_NUM_THREADS"] != "1":
        raise RuntimeError("Require CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Phase", phase, "count", count, "Torch", torch.__version__, "NumPy", np.__version__, flush=True)
    if phase == "pilot":
        smoke()
        for result in parallel(pilot, [2, 3]):
            print(
                "CPU sec natural+arms by length; forecast incl grid setup; two scoring passes; total; RSS KiB",
                result,
            )
    if phase in ("predict", "all"):
        smoke()
        jobs = [(4, seeds), (10, seeds), (3, seeds)]
        pred = {k: v for rows in parallel(batch_forecast, jobs) for k, v in rows.items()}
        print("forecast", seeds, "Sobol", SOBOL, "sha256", digest(pred), flush=True)
        save(CACHE / "forecast.npz", pred)
    if phase in ("controls", "all"):
        jobs = [(4, seeds), (10, seeds), (3, seeds)]
        rows = {k: v for z in parallel(project_job, jobs) for k, v in z.items()}
        print("H/A projected controls", seeds, "sha256", digest(rows), flush=True)
        save(CACHE / "controls.npz", rows)
    if phase in ("train", "all"):
        pred = load(CACHE / "forecast.npz")
        assert all(len(v) == count for v in pred.values())
        print("frozen", digest(pred), flush=True)
        for result in parallel(train_one, seeds[args.start : args.stop]):
            print("seed weight digest CPU_s peak_KiB", *result, flush=True)
    if phase in ("repeat", "all") and args.repeats:
        from controls import replay

        jobs = [(s, args.horizon) for s in seeds[args.start : args.repeats]]
        repeats = stack(list(parallel(replay, jobs)))
        if args.start:
            first = load(CACHE / "repeat.npz")
            assert all(len(v) == args.start for v in first.values())
            repeats = {k: np.concatenate((first[k], v)) for k, v in repeats.items()}
        print("Repeat batches", args.repeats, args.horizon, digest(repeats), flush=True)
        save(CACHE / "repeat.npz", repeats)
    if phase in ("pack", "score", "saved", "all"):
        source = HERE if phase == "saved" else CACHE
        pred = load(source / "forecast.npz")
        paths = (
            load(HERE / "states.npz")
            if phase == "saved"
            else stack([load(CACHE / f"{seed}.npz") for seed in seeds])
        )
        print("all states", digest(paths), "forecasts", digest(pred), flush=True)
        if phase != "saved":
            save(CACHE / "states.npz", paths)
        if phase == "pack":
            return
        for b in (MAIN, MAIN + 10):
            jobs = [(single(paths, i), single(pred, i), b, ROWS) for i in range(count)]
            data = stack(list(parallel(score_seed, jobs)))
            print("PCG64", b, "score digest", digest(data), flush=True)
            save(CACHE / f"metrics{b}.npz", data)
    if phase in ("check", "all"):
        from audit import audit

        audit(CACHE)
    if phase in ("report", "saved", "all"):
        from controls import theory
        from degree import degree
        from report import report

        theory()
        report(CACHE)
        if phase == "saved":
            from audit import witnesses

            witnesses(HERE)

        degree(CACHE, MAIN, HERE if phase == "saved" else CACHE)
        degree(CACHE, MAIN + 10, HERE if phase == "saved" else CACHE)
    if phase in ("extra", "report", "all"):
        from controls import alternative, projected

        projected(CACHE)
        if args.repeats:
            from crossover import diagnose

            alternative(CACHE)
            diagnose(CACHE)
    if phase in ("rates", "all") and args.rates:
        from crossover import rates

        rates(CACHE, args.rates)


if __name__ == "__main__":
    t0 = monotonic()
    main()
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(
        f"Cost CPU_s {process_time() + children.ru_utime + children.ru_stime:.3f} "
        f"wall_s {monotonic() - t0:.3f} parent_KiB {resource.getrusage(0).ru_maxrss} "
        f"max_child_KiB {children.ru_maxrss}"
    )
