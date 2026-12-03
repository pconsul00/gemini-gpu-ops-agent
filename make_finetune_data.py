"""
Generate LoRA / QLoRA fine-tuning data for the GPU ops agent
============================================================
Builds tool-calling conversations for many simulated clusters (seeds that are NOT
the evaluation cluster, seed 42), with problems placed on random nodes and GPUs,
and with question wording that differs from the evaluation questions. This keeps
the evaluation honest: the model must learn the behavior (call the right tools,
read every GPU, count running scavenger jobs), not memorize the test.

Each conversation is split into one training example per assistant turn, so that
with --mask-prompt the model learns every decision: each tool call and the final answer.

Output (mlx-lm "tools" chat format):
  data/train.jsonl   data/valid.jsonl

Usage:
  python make_finetune_data.py --train-clusters 200 --valid-clusters 20
"""

import argparse
import json
import os
import random

os.environ.setdefault("GEMINI_API_KEY", "not-needed-for-data-generation")
import ops_agent as oa          # noqa: E402
import eval_agent as ev         # noqa: E402

EVAL_SEED = 42

# Question wordings: none of these is an evaluation question.
Q_SUMMARY = [
    "Summarize the current health of the GPU cluster.",
    "How is the cluster doing right now?",
    "Give me a quick status report on the cluster.",
    "Are there any problems on the cluster I should know about?",
    "What's the overall state of the GPU nodes at the moment?",
]
Q_THERMAL = [
    "Which GPUs are overheating or hitting their power cap?",
    "Check GPU temperatures and power draw. Anything I should worry about?",
    "Is any GPU running too hot right now? What should I do?",
    "Find GPUs that are near their thermal or power limits.",
]
Q_QUEUE = [
    "Why are jobs stuck in the queue, and what would preempting scavenger jobs free up?",
    "How many GPUs would we get back by preempting the scavenger work? Also, why are jobs waiting?",
    "Explain the pending jobs and how many GPUs preempting scavenger jobs would release.",
    "What's blocking the queue, and would killing scavenger jobs help?",
]
Q_NODE = [
    "Can {node} go back into service?",
    "Is it safe to resume {node}?",
    "Should I undrain {node} now?",
    "Is {node} ready to take jobs again?",
]
assert not set(Q_SUMMARY + Q_THERMAL + Q_QUEUE) & set(oa.DEMO_QUESTIONS)

# JSON schemas for the three tools (what the model sees in its prompt).
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_gpu_metrics",
        "description": "Return current GPU utilization, memory, temperature and power for one node or all nodes.",
        "parameters": {"type": "object", "properties": {
            "node": {"type": "string", "description": 'A node name such as "gpu-node-01", or "all" for every node.'}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_slurm_jobs",
        "description": "Return Slurm jobs, optionally filtered by state and user.",
        "parameters": {"type": "object", "properties": {
            "state": {"type": "string", "description": '"RUNNING", "PENDING" or "all".'},
            "user": {"type": "string", "description": 'A user name, or "all".'}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_node_health",
        "description": "Return Slurm node state, recent GPU XID/ECC error counts and drain reasons.",
        "parameters": {"type": "object", "properties": {
            "node": {"type": "string", "description": 'A node name such as "gpu-node-03", or "all".'}},
            "required": []}}},
]
TOOL_FUNCS = {f.__name__: f for f in oa.TOOLS}


def gpus_s(n):
    return f"{n} GPU" if n == 1 else f"{n} GPUs"


def ids(jobs):
    return ", ".join(str(j["job_id"]) for j in jobs)


# --------------------------------------------------------------------------
# Gold answers, written from the ground truth of the current cluster
# --------------------------------------------------------------------------
def answer_summary(gt):
    parts = []
    for n, g in gt["hot"]:
        parts.append(f"{n} GPU {g['gpu']} is overheating at {g['temperature_c']} C "
                     f"({g['power_w']}/{g['power_limit_w']} W)")
    for n, g in gt["at_limit"]:
        if (n, g) not in gt["hot"]:
            parts.append(f"{n} GPU {g['gpu']} is at its power limit ({g['power_w']}/{g['power_limit_w']} W)")
    for n in gt["xid_nodes"]:
        parts.append(f"{n} logged {oa._NODE_HEALTH[n]['xid_errors_24h']} XID errors in the last 24 hours")
    for n in gt["drained"]:
        running = [j for j in gt["on_drained"] if j["node"] == n]
        tail = f" with job(s) {ids(running)} still running" if running else ""
        parts.append(f"{n} is in DRAIN ({oa._NODE_HEALTH[n]['drain_reason']}){tail}")
    parts.append(f"{len(gt['pending'])} jobs are pending")
    hot_n, hot_g = gt["hot"][0]
    steps = (f"check cooling and airflow on {hot_n} and lower GPU {hot_g['gpu']}'s power cap with nvidia-smi"
             + (f"; reset the failed GPU on {gt['drained'][0]} once its jobs finish" if gt["drained"] else ""))
    return "The cluster is degraded. " + "; ".join(parts) + f". Next step: {steps}."


def answer_thermal(gt):
    lines = []
    for n, g in gt["hot"]:
        lines.append(f"- {n} GPU {g['gpu']} is overheating at {g['temperature_c']} C, drawing "
                     f"{g['power_w']}/{g['power_limit_w']} W, which is at its power limit.")
    for n, g in gt["at_limit"]:
        if (n, g) not in gt["hot"]:
            lines.append(f"- {n} GPU {g['gpu']} is at its power limit ({g['power_w']}/{g['power_limit_w']} W) "
                         f"at {g['temperature_c']} C.")
    watch = [(n, g) for n, lst in oa._GPU_STATE.items() for g in lst
             if 83 <= g["temperature_c"] <= 85]
    for n, g in watch:
        lines.append(f"- Watch: {n} GPU {g['gpu']} is at {g['temperature_c']} C, close to the 85 C threshold.")
    hot_n, hot_g = gt["hot"][0]
    return ("Yes, there are GPUs at risk:\n" + "\n".join(lines) +
            f"\nNext step: check fans and airflow on {hot_n}, lower GPU {hot_g['gpu']}'s power cap with "
            f"nvidia-smi -i {hot_g['gpu']} -pl, and ask users on that node to checkpoint if the temperature stays above 85 C.")


REASON_TEXT = {"QOSMaxGRESPerUser": "the user is at the per-user GPU limit (QOSMaxGRESPerUser)",
               "Priority": "a higher-priority job is ahead of it (Priority)",
               "Resources": "not enough free GPUs on any node (Resources)"}


def answer_queue(gt):
    by_reason = {}
    for j in gt["pending"]:
        by_reason.setdefault(j["pending_reason"], []).append(j)
    lines = [f"{len(gt['pending'])} jobs are pending:"]
    for r, js in sorted(by_reason.items()):
        lines.append(f"- {ids(js)}: {REASON_TEXT[r]}.")
    rs = gt["running_scav"]
    freed = sum(j["gpus"] for j in rs)
    if rs:
        detail = ", ".join(f"{j['job_id']} ({gpus_s(j['gpus'])} on {j['node']})" for j in rs)
        lines.append(f"Preempting the running scavenger jobs {detail} would free {gpus_s(freed)}. "
                     "Pending scavenger jobs are not running, so preempting them frees nothing.")
        on_drain = [j for j in rs if j["node"] in gt["drained"]]
        if on_drain:
            lines.append(f"Note: {ids(on_drain)} run on a drained node, so those GPUs would not be schedulable.")
    else:
        lines.append("No scavenger jobs are running, so preempting scavenger work would free 0 GPUs.")
    return "\n".join(lines)


def answer_node(gt, node):
    h = oa._NODE_HEALTH[node]
    running = [j for j in oa._JOBS if j["state"] == "RUNNING" and j["node"] == node]
    if "DRAIN" in h["state"]:
        ecc_gpu = h["drain_reason"].split("GPU ")[1].split(",")[0]
        jobs_txt = (f"Jobs {ids(running)} are still running on it, so the GPU cannot be reset yet."
                    if running else "No jobs are running on it.")
        return (f"No, {node} is not safe to put back into service yet. It is drained after an ECC error on GPU {ecc_gpu} "
                f"({h['ecc_errors_24h']} in the last 24 hours). {jobs_txt} Next step: "
                + ("wait for those jobs to finish, then " if running else "")
                + f"reset GPU {ecc_gpu} (or reboot the node), verify ECC counts are clean with nvidia-smi -q -d ECC, "
                f"and resume it with scontrol update NodeName={node} State=RESUME.")
    return (f"{node} is not drained (state {h['state']}), so it is already in service. "
            f"It has {h['ecc_errors_24h']} ECC and {h['xid_errors_24h']} XID errors in the last 24 hours.")


# --------------------------------------------------------------------------
def conversation(question, plan, final_text):
    """plan: list of (tool_name, args). One tool call per assistant turn (Llama 3.x templates)."""
    msgs = [{"role": "system", "content": oa.SYSTEM_PROMPT}, {"role": "user", "content": question}]
    examples = []
    for name, args in plan:
        call = {"role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}
        examples.append({"messages": msgs + [call], "tools": TOOL_SPECS})
        result = TOOL_FUNCS[name](**args)
        msgs = msgs + [call, {"role": "tool", "content": json.dumps(result, separators=(",", ":"))}]
    examples.append({"messages": msgs + [{"role": "assistant", "content": final_text}], "tools": TOOL_SPECS})
    return examples


def cluster_examples(seed, rng):
    oa.use_cluster(seed)
    gt = ev.ground_truth()
    ex = []
    ex += conversation(rng.choice(Q_SUMMARY),
                       [("get_node_health", {"node": "all"}), ("get_gpu_metrics", {"node": "all"}),
                        ("get_slurm_jobs", {"state": "all"})], answer_summary(gt))
    ex += conversation(rng.choice(Q_THERMAL), [("get_gpu_metrics", {"node": "all"})], answer_thermal(gt))
    ex += conversation(rng.choice(Q_QUEUE), [("get_slurm_jobs", {"state": "all"})], answer_queue(gt))
    node = gt["drained"][0] if rng.random() < 0.8 or not gt["drained"] else rng.choice(oa.NODES)
    if not gt["drained"]:
        node = rng.choice(oa.NODES)
    ex += conversation(rng.choice(Q_NODE).format(node=node),
                       [("get_node_health", {"node": node}), ("get_slurm_jobs", {"state": "RUNNING"})],
                       answer_node(gt, node))
    return ex


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-clusters", type=int, default=200)
    p.add_argument("--valid-clusters", type=int, default=20)
    p.add_argument("--out", default="data")
    args = p.parse_args()

    rng = random.Random(0)
    train_seeds = range(1000, 1000 + args.train_clusters)
    valid_seeds = range(5000, 5000 + args.valid_clusters)
    assert EVAL_SEED not in train_seeds and EVAL_SEED not in valid_seeds

    os.makedirs(args.out, exist_ok=True)
    for split, seeds in (("train", train_seeds), ("valid", valid_seeds)):
        rows = [e for s in seeds for e in cluster_examples(s, rng)]
        rng.shuffle(rows)
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{split}: {len(rows)} examples from {len(seeds)} clusters -> {args.out}/{split}.jsonl")
    oa.use_cluster(EVAL_SEED)  # leave the module on the evaluation cluster


if __name__ == "__main__":
    main()
