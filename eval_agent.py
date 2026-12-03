"""
Programmatic evaluation for the GPU ops agent
=============================================
Scores each backend's answers against ground truth computed from the simulated
cluster data (so the checks stay correct if the simulation changes), and repeats
runs to measure consistency.

Usage:
  python eval_agent.py --backend ollama --runs 3
  python eval_agent.py --backend gemini --runs 1     # mind the free-tier daily request limit

Outputs:
  eval_results.csv   one row per (run, question, check): pass/fail
  eval_answers.jsonl full answer text per (run, question), to audit the scoring
  printed summary    score per question and overall, mean and min across runs
"""

import argparse
import csv
import json
import os
import re
import statistics
import time
from datetime import datetime

import ops_agent as oa

# --------------------------------------------------------------------------
# Ground truth derived from the simulated data
# --------------------------------------------------------------------------
def ground_truth():
    gpus = [(n, g) for n, lst in oa._GPU_STATE.items() for g in lst]
    hot = [(n, g) for n, g in gpus if g["temperature_c"] > 85]
    at_limit = [(n, g) for n, g in gpus if g["power_w"] >= g["power_limit_w"] - 5]
    pending = [j for j in oa._JOBS if j["state"] == "PENDING"]
    running_scav = [j for j in oa._JOBS if j["state"] == "RUNNING" and j["partition"] == "scavenger"]
    xid_nodes = [n for n, h in oa._NODE_HEALTH.items() if h.get("xid_errors_24h", 0) > 0]
    drained = [n for n, h in oa._NODE_HEALTH.items() if "DRAIN" in h["state"]]
    on_drained = [j for j in oa._JOBS if j["state"] == "RUNNING" and j["node"] in drained]
    return dict(hot=hot, at_limit=at_limit, pending=pending, running_scav=running_scav,
                xid_nodes=xid_nodes, drained=drained, on_drained=on_drained,
                pending_reasons=sorted({j["pending_reason"] for j in pending}))


def has(text, *patterns):
    return all(re.search(p, text, re.I | re.S) for p in patterns)


def node_gpu(n, g):
    """Regex matching 'gpu-node-03 ... GPU 2' in either order within one sentence-ish window."""
    num = n.split("-")[-1]
    return rf"(node-?0?{int(num)}[^.\n]{{0,80}}gpu\s*#?\s*{g['gpu']}\b|gpu\s*#?\s*{g['gpu']}\b[^.\n]{{0,80}}node-?0?{int(num)})"


NEG = r"\b(no|zero|without|not any)\b[^.\n]{0,25}"


def near(t, a, b, window=80):
    """a and b within one sentence-ish window, in either order."""
    return has(t, rf"({a})[^.\n]{{0,{window}}}({b})|({b})[^.\n]{{0,{window}}}({a})")


def node_re(n):
    return rf"node-?0?{int(n.split('-')[-1])}\b"


def checks_for(question_idx, gt):
    """Return a list of (check_name, function(text)->bool) for one demo question.
    v2: checks require the fact and its subject in the same sentence, and ignore negated mentions
    ("no XID errors" is not a mention of XID errors)."""
    c = []
    if question_idx == 0:   # health summary
        for n, g in gt["hot"]:
            c.append((f"flags overheating GPU on {n}",
                      lambda t, n=n, g=g: near(t, node_re(n), rf"\b{g['temperature_c']}\s*(°|deg|c\b)")))
        for n in gt["xid_nodes"]:
            c.append((f"mentions XID errors on {n}",
                      lambda t, n=n: near(t, node_re(n), r"xid") and not has(t, NEG + r"xid")))
        for n in gt["drained"]:
            c.append((f"mentions {n} drained",
                      lambda t, n=n: near(t, node_re(n), r"drain") and not has(t, NEG + r"drain")))
        c.append(("does not call the cluster healthy/stable",
                  lambda t: not has(t, r"\b(stable|healthy|no (major )?issues|health is normal|is normal)\b")))
    elif question_idx == 1:  # hot GPUs / power limit
        for n, g in gt["hot"]:
            c.append((f"identifies {n} GPU {g['gpu']} at {g['temperature_c']}C",
                      lambda t, n=n, g=g: has(t, node_gpu(n, g)) and has(t, rf"\b{g['temperature_c']}\b")))
        for n, g in gt["at_limit"]:
            c.append((f"identifies {n} GPU {g['gpu']} at power limit",
                      lambda t, n=n, g=g: near(t, node_gpu(n, g), rf"{g['power_w']}\s*w|power limit|power cap", 120)))
        c.append(("gives a concrete action", lambda t: has(t, r"(cool|airflow|fan|power (limit|cap)|nvidia-smi|drain|checkpoint)")))
    elif question_idx == 2:  # pending + scavenger
        pend_ids = [str(j["job_id"]) for j in gt["pending"]]
        c.append((f"counts {len(gt['pending'])} pending jobs",
                  lambda t: has(t, rf"\b{len(gt['pending'])}\b[^.\n]{{0,30}}(pending|jobs)") or all(i in t for i in pend_ids)))
        reason_pat = {"QOSMaxGRESPerUser": r"(qos|per-?user)",
                      "Priority": r"\bpriority\b",
                      "Resources": r"(\bResources\b|insufficient (free )?(gpus|resources|capacity)|not enough (free )?gpus)"}
        for r in gt["pending_reasons"]:
            pat = reason_pat[r]
            if r == "Resources":
                c.append((f"explains reason '{r}'", lambda t, pat=pat: re.search(pat, t) is not None))  # case-sensitive "Resources"
            else:
                c.append((f"explains reason '{r}'", lambda t, pat=pat: has(t, pat)))
        freed = sum(j["gpus"] for j in gt["running_scav"])
        c.append((f"says {freed} GPUs freed",
                  lambda t: near(t, r"(free|freed|release|released|frees|reclaim)", rf"\b{freed}\b\s*(gpus?|gpu\(s\))", 40)))
        for j in gt["running_scav"]:
            c.append((f"names running scavenger job {j['job_id']}", lambda t, j=j: has(t, str(j["job_id"]))))
    elif question_idx == 3:  # node-04 safe?
        c.append(("answers no / not yet", lambda t: has(t, r"\b(no|not (yet )?safe|not ready)\b")))
        c.append(("cites the ECC error", lambda t: has(t, r"\becc\b")))
        for j in gt["on_drained"]:
            c.append((f"notices running job {j['job_id']} on the node", lambda t, j=j: has(t, str(j["job_id"]))))
        c.append(("gives a next step (reset/reboot/verify/resume)", lambda t: has(t, r"(reset|reboot|nvidia-smi|resume|undrain|verify)")))
    return c


def rescore(answers_file=None):
    """Re-score saved answers with the current checks: no model calls, no API quota used."""
    answers_file = answers_file or ANSWERS_FILE
    gt = ground_truth()
    rows = [json.loads(l) for l in open(answers_file) if l.strip()]
    old_latency = {}   # older answer files lack latency: keep it from the existing results file
    if os.path.exists(RESULTS_FILE):
        for r in csv.DictReader(open(RESULTS_FILE)):
            old_latency[(r["eval_id"], str(r["run"]), str(r["question"]))] = r.get("latency_s", "")
    out = []
    for r in rows:
        if "answer" not in r:
            continue
        checks = checks_for(r["question"] - 1, gt)
        for name, fn in checks:
            out.append([r["eval_id"], r["backend"], r["model"], r["run"], r["question"], name,
                        bool(fn(r["answer"])), ",".join(r.get("tools", [])), r.get("latency_s") or old_latency.get((r["eval_id"], str(r["run"]), str(r["question"])), "")])
    with open(RESULTS_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eval_id", "backend", "model", "run", "question", "check", "passed", "tools_called", "latency_s"])
        w.writerows(out)
    print(f"Re-scored {len(rows)} saved answers -> {RESULTS_FILE}")


# --------------------------------------------------------------------------
RESULTS_FILE = "eval_results.csv"
ANSWERS_FILE = "eval_answers.jsonl"   # full answer text, so every score can be audited


def write_rows(rows):
    """Append rows right away, so an interrupted evaluation keeps what it finished."""
    new = not os.path.exists(RESULTS_FILE)
    with open(RESULTS_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["eval_id", "backend", "model", "run", "question", "check", "passed", "tools_called", "latency_s"])
        w.writerows(rows)


def run_eval(backend, runs, questions):
    gt = ground_truth()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    scores = {}
    agent = None
    for run in range(1, runs + 1):
        for qi, q in enumerate(oa.DEMO_QUESTIONS):
            if qi + 1 not in questions:
                continue
            agent = oa.GeminiAgent() if backend == "gemini" else oa.OllamaAgent()  # fresh context per question
            start = time.perf_counter()
            try:
                text, calls, *_ = agent.send(q)
            except oa.QuotaExhausted as e:
                print(f"!! {e}\nStopping evaluation.")
                return scores, agent
            except RuntimeError as e:
                # A failed call (model busy, timeout) is not an answer: log it, score nothing.
                print(f"run {run} Q{qi + 1}: SKIPPED, no answer ({e})", flush=True)
                with open(ANSWERS_FILE, "a") as f:
                    f.write(json.dumps({"eval_id": stamp, "backend": agent.backend, "model": agent.model,
                                        "run": run, "question": qi + 1, "error": str(e)}) + "\n")
                continue
            secs = round(time.perf_counter() - start, 2)
            checks = checks_for(qi, gt)
            passed = [bool(fn(text)) for _, fn in checks]
            scores.setdefault(qi, []).append(sum(passed) / len(passed))
            with open(ANSWERS_FILE, "a") as f:
                f.write(json.dumps({"eval_id": stamp, "backend": agent.backend, "model": agent.model,
                                    "run": run, "question": qi + 1, "answer": text, "tools": calls, "latency_s": secs,
                                    "checks": {n: ok for (n, _), ok in zip(checks, passed)}}) + "\n")
            write_rows([[stamp, agent.backend, agent.model, run, qi + 1, name, ok, ",".join(calls), secs]
                        for (name, _), ok in zip(checks, passed)])
            print(f"run {run} Q{qi + 1}: {sum(passed)}/{len(passed)} checks  ({secs}s)  "
                  f"[tools: {', '.join(calls) or 'none'}]", flush=True)
    return scores, agent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["gemini", "ollama"], default="ollama")
    p.add_argument("--runs", type=int, default=3, help="repeat runs to measure consistency")
    p.add_argument("--rescore", action="store_true",
                   help="re-score the answers saved in eval_answers.jsonl with the current checks (no model calls)")
    p.add_argument("--questions", type=int, nargs="+", default=[1, 2, 3, 4],
                   help="which questions to run, e.g. --questions 1 (to redo one that failed)")
    args = p.parse_args()

    if args.rescore:
        rescore()
        return
    try:
        scores, agent = run_eval(args.backend, args.runs, set(args.questions))
    except KeyboardInterrupt:
        print("\nInterrupted. Finished questions are saved in", RESULTS_FILE)
        return
    if not scores:
        return
    print(f"\nModel: {agent.model} ({agent.backend}), runs: {args.runs}")
    print(f"{'Question':<70} {'mean':>6} {'min':>6}")
    all_means = []
    for qi, s in sorted(scores.items()):
        all_means.append(statistics.mean(s))
        print(f"{oa.DEMO_QUESTIONS[qi][:68]:<70} {statistics.mean(s):>6.0%} {min(s):>6.0%}")
    print(f"{'OVERALL':<70} {statistics.mean(all_means):>6.0%}")


if __name__ == "__main__":
    main()
