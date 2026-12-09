"""Confirmatory tables of #1233 (run confirmatory-1): H1 to H5 of PREREG.md, as amended on 9 Dec.

Written on 9 Dec 2026 while the confirmatory runs were still going, before any of their
scores was read. Why it exists: the amendment fixes the split (100 calibration prompts,
200 held out, from split.json) and decides groups by rule B on distinct held-out prompts,
but the frozen baselines.py cuts its own 50/50 split and the frozen fq_an.py has no
groups and hard-coded Llama file names. This script applies the amendment's split and
rules and takes every per-answer statistic from the frozen code: it imports baselines.py
(checked against its frozen SHA-256) for the pilot KL, the LOGIC-style KS and the
first-token gap, and computes drift exactly as fq_an.py does. `--frozen` also runs the
frozen scripts unchanged on copies of the files under the names they expect, so results
under both plans are reported (PREREG section 5).

Files of a run directory (written by fixe_conf1.ps1), for family f in q25, g4, l31:
  {f}_{k}_A_{gen,view20,lpref}  k in q8, q6, q4m, q4s: node on CUDA, Q8_0 reference on CPU
  {f}_fq{k}_A_{gen,view20,lpref,score}  k in q4m, q4s: forgers (Q4 text, Q8_0 top 20)
  {f}_q8_A_score                 honest drift
  {f}_q8_B_{gen,view20,lpref}    node on CPU, Q8_0 reference on CUDA

Verdicts. A rate with a 95% Clopper-Pearson interval is "supported" when the whole
interval is on the right side of the bound, "not supported" when it is wholly on the
wrong side, "inconclusive" otherwise. Group rates come from 1,000 draws of a finite set
and have no binomial interval: their verdict compares the point estimate with the bound.
H5 compares point estimates of detection rates on the same answers.

usage: python -I confirm_conf1.py <run dir> <split.json> [out.json] [--frozen]
"""
import hashlib
import json
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from scipy.stats import beta

HERE = Path(__file__).resolve().parent
FROZEN = {"baselines.py": "03c8f1153a8489c85580d0785c7e461bff46ddadb2afb77a7a29899d2c2675eb",
          "fq_an.py": "250ea96e3aba1363ef8b742e7ccbb816ff22ed6357209896b3ee510360efce0c"}
for name, digest in FROZEN.items():
    data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit(f"{name} differs from the frozen file")

FROZEN_FLAG = "--frozen" in sys.argv[1:]
args = [a for a in sys.argv[1:] if a != "--frozen"]
RUN, SPLIT = Path(args[0]), Path(args[1])
OUT = Path(args[2]) if len(args) > 2 else None
sys.argv = [sys.argv[0], str(RUN)]  # baselines.py reads its directory at import
sys.path.insert(0, str(HERE))
import baselines as B  # noqa: E402

FAMILIES = ("q25", "g4", "l31")
SUBS = ("q6", "q4m", "q4s")
FORGERS = ("fqq4m", "fqq4s")
MIN_DRIFT = 32  # as in fq_an.py and PREREG section 4
GROUP = 5
rows = B.rows


def lower95(k, n):
    return 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))


def rate(k, n):
    return {"k": k, "n": n, "rate": k / n if n else None,
            "ci95": [lower95(k, n), B.upper95(k, n)] if n else None}


def verdict_at_least(r, bound):
    lo, hi = r["ci95"]
    return "supported" if lo >= bound else "not supported" if hi < bound else "inconclusive"


def verdict_at_most(r, bound):
    lo, hi = r["ci95"]
    return "supported" if hi <= bound else "not supported" if lo > bound else "inconclusive"


def halves():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))["prompts"]
    return {s["line"]: s["half"] for s in split}


HALF = halves()


def answers(base):
    """Per-answer statistics of one set, keyed by prompt line. Answers under MIN_TOKENS
    (pilot, baselines) or MIN_DRIFT (drift) get None for those statistics and are counted."""
    gen = rows(RUN / f"{base}_gen.jsonl")
    view = rows(RUN / f"{base}_view20.jsonl")
    lpref = rows(RUN / f"{base}_lpref.jsonl")
    score_path = RUN / f"{base}_score.jsonl"
    score = rows(score_path) if score_path.exists() else [None] * len(gen)
    if not (len(gen) == len(view) == len(lpref) == len(score)):
        sys.exit(f"{base}: files of different lengths")
    out = []
    for index, (g, v, r, s) in enumerate(zip(gen, view, lpref, score)):
        a = {"line": g["i"], "half": HALF[g["i"]], "pilot": None, "logic_ks": None,
             "logic_p": None, "first_token": None, "drift": None}
        if len(v["top5"]) >= B.MIN_TOKENS:
            a.update(B.stats_for(v, r, index))
        if s is not None and len(s.get("lpt") or []) >= MIN_DRIFT:
            a["drift"] = statistics.mean(x + h for x, h in zip(s["lpt"], s["H"]))
        out.append(a)
    return out


def values(answers_, key, half=None):
    return [a[key] for a in answers_ if a[key] is not None and (half is None or a["half"] == half)]


def group_rate(vals, flag, rng):
    draws = [sum(rng.sample(vals, GROUP)) / GROUP for _ in range(B.DRAWS)]
    return sum(flag(d) for d in draws) / B.DRAWS


def family_tables(f):
    t = {"excluded_short": {}}
    honest = {pair: answers(f"{f}_q8_{pair}") for pair in ("A", "B")}
    subs = {k: answers(f"{f}_{k}_A") for k in SUBS}
    forgers = {k: answers(f"{f}_{k}_A") for k in FORGERS}
    for name, a in [*(("q8_" + p, x) for p, x in honest.items()), *subs.items(), *forgers.items()]:
        t["excluded_short"][name] = sum(x["pilot"] is None for x in a)

    # H1: single-answer pilot rule, threshold = highest calibration value, per pair.
    thresholds = {}
    t["H1"] = {}
    for pair, a in honest.items():
        cal, held = values(a, "pilot", "calibration"), values(a, "pilot", "held_out")
        thresholds[pair] = max(cal)
        r = rate(sum(x > thresholds[pair] for x in held), len(held))
        t["H1"][pair] = {"threshold": thresholds[pair], "calibration": len(cal),
                         "held_out_false_alarms": r, "verdict": verdict_at_most(r, 0.05)}

    # H2, H3, H5 on pair A. Calibrated baselines use the same rule on their own statistic.
    calib = {test: max(values(honest["A"], test, "calibration")) for test in ("pilot", "logic_ks", "first_token")}
    t["calibrated_thresholds_A"] = calib
    t["substitutions"] = {}
    for k, a in subs.items():
        entry = {}
        for test in ("pilot", "logic_ks", "first_token"):
            vals = values(a, test)
            entry[test] = rate(sum(v > calib[test] for v in vals), len(vals))
            entry[test]["auc_vs_honest"] = B.auc(values(honest["A"], test), vals)
        p = values(a, "logic_p")
        entry["logic_published_p095"] = rate(sum(x < 0.95 for x in p), len(p))
        rng = random.Random(B.SEED)
        held = values(a, "pilot", "held_out")
        entry["pilot_groups_of_5_ruleB"] = group_rate(held, lambda d: d > calib["pilot"], rng)
        t["substitutions"][k] = entry
    t["H2"] = {k: {"pilot": t["substitutions"][k]["pilot"],
                   "verdict": verdict_at_least(t["substitutions"][k]["pilot"], 0.95)} for k in ("q4m", "q4s")}
    q6 = t["substitutions"]["q6"]
    single = verdict_at_least(q6["pilot"], 0.90)
    groups = "supported" if q6["pilot_groups_of_5_ruleB"] >= 0.99 else "not supported"
    t["H3"] = {"single": q6["pilot"], "single_verdict": single,
               "groups_of_5_ruleB": q6["pilot_groups_of_5_ruleB"], "groups_verdict": groups}
    t["H5"] = {}
    for k in SUBS:
        e = t["substitutions"][k]
        others = {b: e[b]["rate"] for b in ("logic_ks", "first_token", "logic_published_p095")}
        t["H5"][k] = {"pilot": e["pilot"]["rate"], **others,
                      "verdict": "supported" if all(e["pilot"]["rate"] >= v for v in others.values()) else "not supported"}

    # H4: drift, threshold = lowest honest calibration drift (pair A); groups of 5 by rule B
    # (group mean below the single-answer threshold), from distinct held-out prompts.
    cal_d = values(honest["A"], "drift", "calibration")
    held_d = values(honest["A"], "drift", "held_out")
    td = min(cal_d)
    rng = random.Random(B.SEED)
    honest_groups = group_rate(held_d, lambda d: d < td, rng)
    t["H4"] = {"drift_threshold": td, "calibration": len(cal_d), "held_out": len(held_d),
               "honest_single_false_alarms": rate(sum(x < td for x in held_d), len(held_d)),
               "honest_groups_of_5_false_alarms": honest_groups}
    for k, a in forgers.items():
        held = values(a, "drift", "held_out")
        caught = group_rate(held, lambda d: d < td, rng)
        allv = values(a, "drift")
        t["H4"][k] = {"single": rate(sum(x < td for x in allv), len(allv)), "groups_of_5_ruleB": caught,
                      "verdict": "supported" if caught >= 0.90 and honest_groups <= 0.05 else "not supported"}
    return t


def frozen_runs(f, workdir):
    """The frozen scripts, unchanged, on renamed copies (their own 50/50 split)."""
    out = {}
    d = Path(workdir) / f
    d.mkdir()
    copy = lambda src, dst: shutil.copyfile(RUN / src, d / dst)
    for kind in ("gen", "view20", "lpref"):
        copy(f"{f}_q8_A_{kind}.jsonl", f"{f}_q8_cal_A_{kind}.jsonl")
    for k in SUBS:
        copy(f"{f}_{k}_A_lpref.jsonl", f"{f}_q8_swapfrom_{k}A_lpref.jsonl")
        copy(f"{f}_{k}_A_view20.jsonl", f"{f}_{k}_{k}A_view20.jsonl")
    res = subprocess.run([sys.executable, "-I", str(HERE / "baselines.py"), str(d), str(d / "b.json"), f"{f}_q8"],
                         capture_output=True, text=True, encoding="utf-8")
    out["baselines_pair_A"] = json.loads((d / "b.json").read_text(encoding="utf-8")) if res.returncode == 0 else res.stderr[-2000:]
    names = {"q8": "l31_q8_cal_t07cuda100", "fqq4m": "l31_q8_forgeq4m_t07", "fqq4s": "l31_q8_forgeq4s_t07"}
    for k, label in names.items():
        for kind in ("gen", "view20", "lpref", "score"):
            copy(f"{f}_{k}_A_{kind}.jsonl", f"{label}_{kind}.jsonl")
    res = subprocess.run([sys.executable, "-I", str(HERE / "fq_an.py"), str(d), str(d / "fq.json")],
                         capture_output=True, text=True, encoding="utf-8")
    out["fq_an"] = json.loads((d / "fq.json").read_text(encoding="utf-8")) if res.returncode == 0 else res.stderr[-2000:]
    return out


def main():
    report = {"run": str(RUN), "split": {h: sum(v == h for v in HALF.values()) for h in ("calibration", "held_out")}}
    present = [f for f in FAMILIES if (RUN / f"{f}_q8_B_lpref.jsonl").exists()]
    report["families"] = {f: family_tables(f) for f in present}
    report["missing_families"] = [f for f in FAMILIES if f not in present]
    if FROZEN_FLAG:
        with tempfile.TemporaryDirectory() as w:
            report["frozen_scripts_unchanged"] = {f: frozen_runs(f, w) for f in present}
    text = json.dumps(report, indent=1)
    print(text)
    if OUT:
        OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
