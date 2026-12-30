#!/usr/bin/env python3
"""How far the default tiny run moves with the torch build, the CPU, the threads and the seed — the evidence behind
tests/test_tinylm_torch.py::check_claims.

A seeded run is the run of one torch build on one CPU with one thread count. From 2.14.0 to 2.16.0, exp and log
round differently in the last bit (softmax, log_softmax and cross_entropy are bit-identical), and thread counts and
CPU levels split the sums differently. Training on the teacher's logits and sampling from the student grow that into
a different model. The tiny task has a sudden step: a student gets the running sums right, or it does not yet.
Rounding moves that step, sometimes past the end of the 1,500-step budget.

    python3 tools/torch_sensitivity.py run OUT_DIR                         # seeds 0-9, 2 threads (~1.5 min a run)
    python3 tools/torch_sensitivity.py run OUT_DIR --seeds 0 --threads 1 4 --jobs 1
    python3 tools/torch_sensitivity.py run OUT_DIR --seeds 0 --isa avx2 default       # ATEN_CPU_CAPABILITY
    python3 tools/torch_sensitivity.py run OUT_DIR --seeds 0 --ulp 1 2 3   # last-bit noise on the initial weights
    python3 tools/torch_sensitivity.py run OUT_DIR --python OTHER_VENV/bin/python     # another torch build
    python3 tools/torch_sensitivity.py summarize OUT_DIR                   # every run, then every claim's margin

Do not run more threads in total than the machine has CPUs: OpenMP's spinning threads then stall each other.

Measured 2026-12-27 on an x86_64 CPU with AVX-512: 41 runs (torch 2.16.0: seeds 0-9 at 2 threads, seeds 0-4 at 1,
seeds 0-2 at 4, seed 0 at the AVX2 and baseline levels, 12 noise seeds; torch 2.14.0: seeds 0-4 at 2 threads, seed 0
at 1 and 4 and at the two levels). "Learned" = final accuracy at least 0.52; no distilled student ended between
0.461 and 0.578.

    holds in 41 of 41   hard writes the full scratchpad < 40%, the teacher > 40%; kd and seqkd write it > hard + 0.2
                        (gkd: 39 of 41, and > hard + 0.167 in all); each is > 2 tokens longer than hard; seqkd writes it
                        more than the teacher; the filter raises the full share; at least one distilled student learned
    learned students    kd 37 of 41, seqkd 36, gkd 29: every one beats hard on agree, kl, accept and accuracy
                        (the smallest margins: 0.119, 0.137, 0.069, 0.238); gkd's rkl is under kd's in 27 of 27
    does not hold       the lowest KL: gkd 24 of 41, seqkd 10, kd 7 (at seed 0 without noise, over builds, threads and
                        levels: gkd 6 of 10); any "every distilled student beats hard" claim (26 of 41 runs have all
                        three learned; at seed 0 on 2.16.0 the AVX2 level leaves kd at accuracy 0.156)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
METRICS = ("kl", "rkl", "agree", "accept", "accuracy", "full", "length")
DISTILLED = ("kd", "seqkd", "gkd")


def install_ulp_noise(T, seed: int) -> None:
    """Move every initial weight by -1, 0 or +1 unit in the last place at random: a stand-in for a build or a CPU
    that rounds differently and that this machine cannot force."""
    import torch
    build, gen = T.new_model, torch.Generator().manual_seed(seed)

    def new_model(*a, **k):
        m = build(*a, **k)
        with torch.no_grad():
            for p in m.parameters():
                d = torch.randint(-1, 2, p.shape, generator=gen).to(p.dtype)
                p.copy_(torch.where(d == 0, p, torch.nextafter(p, d * float("inf"))))
        return m
    T.new_model = new_model


def collect(seed: int, threads: int, ulp: int | None = None) -> dict:
    """One default run (``DistillConfig()`` with this seed and thread count), in this process, on the CPU."""
    import torch

    from distillab.tinylm import train as T
    if ulp is not None:
        install_ulp_noise(T, ulp)
    r = T.run(T.DistillConfig(seed=seed, threads=threads, device="cpu"), log=lambda *a: None)
    return {"torch": torch.__version__, "cpu": torch.backends.cpu.get_cpu_capability(), "seed": seed, "threads": threads, "ulp": ulp,
            "teacher": r["teacher"]["eval"], "data": r["data"]["seqkd"],
            "students": {m: s["final"] for m, s in r["students"].items()}}


def margins(r: dict) -> dict:
    """Every claim of the slow test as a signed margin: positive means that the claim holds in this run."""
    s, t = r["students"], r["teacher"]
    out = {}
    for m in DISTILLED:
        out[f"{m}: agree over hard"] = s[m]["agree"] - s["hard"]["agree"]
        out[f"{m}: kl under hard"] = s["hard"]["kl"] - s[m]["kl"]
        out[f"{m}: accept over hard"] = s[m]["accept"] - s["hard"]["accept"]
        out[f"{m}: full over hard + 0.2"] = s[m]["full"] - s["hard"]["full"] - 0.2
        out[f"{m}: length over hard + 2"] = s[m]["length"] - s["hard"]["length"] - 2
    out["seqkd: accuracy over hard + 0.3"] = s["seqkd"]["accuracy"] - s["hard"]["accuracy"] - 0.3
    out["kd: accuracy over hard + 0.2"] = s["kd"]["accuracy"] - s["hard"]["accuracy"] - 0.2
    out["gkd: rkl under kd"] = s["kd"]["rkl"] - s["gkd"]["rkl"]
    out["gkd: kl under kd"] = s["kd"]["kl"] - s["gkd"]["kl"]
    out["gkd: kl under seqkd"] = s["seqkd"]["kl"] - s["gkd"]["kl"]
    out["gkd: rkl under seqkd"] = s["seqkd"]["rkl"] - s["gkd"]["rkl"]
    out["gkd: agree over kd"] = s["gkd"]["agree"] - s["kd"]["agree"]
    out["gkd: agree over seqkd"] = s["gkd"]["agree"] - s["seqkd"]["agree"]
    out["seqkd: accuracy over the teacher"] = s["seqkd"]["accuracy"] - t["accuracy"]
    out["filter: full share up"] = r["data"]["full_after"] - r["data"]["full_before"]
    out["hard: full under 0.4"] = 0.4 - s["hard"]["full"]
    out["teacher: full over 0.4"] = t["full"] - 0.4
    return out


def spawn(python: str, out_dir: Path, seed: int, threads: int, isa: str, ulp: int | None) -> str:
    out = out_dir / f"{Path(python).parents[1].name}-s{seed}-t{threads}-{isa}{'' if ulp is None else f'-u{ulp}'}.json"
    if out.exists():
        return f"kept {out.name}"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    if isa != "host":
        env["ATEN_CPU_CAPABILITY"] = isa
    p = subprocess.run([python, __file__, "collect", str(out), "--seed", str(seed), "--threads", str(threads)]
                       + ([] if ulp is None else ["--ulp", str(ulp)]),
                       env=env, capture_output=True, text=True)
    return f"done {out.name}" if p.returncode == 0 else f"FAILED {out.name}: {p.stderr[-400:]}"


def summarize(out_dir: Path) -> str:
    runs = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))]
    runs.sort(key=lambda r: (r["torch"], r["cpu"], r["threads"], r["seed"], -1 if r.get("ulp") is None else r["ulp"]))
    lines = ["| torch | CPU level | threads | seed | last-bit noise | student | " + " | ".join(METRICS) + " |", "|---" * (6 + len(METRICS)) + "|"]
    for r in runs:
        for m, f in [("teacher", r["teacher"]), *r["students"].items()]:
            lines.append(f"| {r['torch']} | {r['cpu']} | {r['threads']} | {r['seed']} | {'none' if r.get('ulp') is None else r['ulp']} | {m} | "
                         + " | ".join(f"{f[c]:.4f}" for c in METRICS) + " |")
    ms = [margins(r) for r in runs]
    lines += ["", f"{'margin (positive = the claim holds)':40s} {'min':>8s} {'max':>8s}   runs that hold"]
    for k in ms[0] if ms else ():
        v = [m[k] for m in ms]
        lines.append(f"{k:40s} {min(v):8.4f} {max(v):8.4f}   {sum(x > 0 for x in v)}/{len(v)}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Repeat the default tiny run over seeds, threads and CPU levels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="one run, in this process")
    c.add_argument("out", type=Path)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--threads", type=int, default=2)
    c.add_argument("--ulp", type=int, help="the seed of the last-bit noise on the initial weights")
    r = sub.add_parser("run", help="many runs, each in its own process, then the table")
    r.add_argument("out_dir", type=Path)
    r.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    r.add_argument("--threads", type=int, nargs="+", default=[2])
    r.add_argument("--isa", nargs="+", default=["host"], choices=["host", "default", "avx2", "avx512"])
    r.add_argument("--ulp", type=int, nargs="+", default=[None], help="seeds of the last-bit noise")
    r.add_argument("--python", default=sys.executable, help="the interpreter of a venv with another torch")
    r.add_argument("--jobs", type=int, default=2)
    s = sub.add_parser("summarize", help="the table again")
    s.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "collect":
        a.out.write_text(json.dumps(collect(a.seed, a.threads, a.ulp), indent=1))
        return 0
    if a.cmd == "run":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(s, t, i, u) for u in a.ulp for i in a.isa for t in a.threads for s in a.seeds]
        with ThreadPoolExecutor(a.jobs) as ex:
            for msg in ex.map(lambda j: spawn(a.python, a.out_dir, *j), jobs):
                print(msg, flush=True)
    print(summarize(a.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
