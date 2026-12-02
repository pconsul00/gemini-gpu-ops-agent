"""
GPU Cluster Operations Agent on Gemini
======================================
A Gemini version of an MCP-style GPU cluster operations agent. Gemini calls
Python "tools" that return GPU, Slurm job and node-health data, then answers
grounded in that data.

All cluster data here is SIMULATED (seeded random numbers), so no real
university or user data is ever sent to the API.

Runs on either backend with the same code:
  * Gemini Developer API (Google AI Studio, free tier):  set GEMINI_API_KEY
  * Vertex AI (Google Cloud, billing on):                set GOOGLE_GENAI_USE_VERTEXAI=true,
                                                          GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION

Every question is logged to metrics.csv (latency + token counts) so you can
compare Gemini with a self-hosted Llama 3.1-70B on vLLM.

Usage:
  python ops_agent.py                 # interactive chat
  python ops_agent.py --demo          # run the built-in demo questions
"""

import argparse
import csv
import os
import random
import sys
import time
from datetime import datetime, timedelta

from google import genai
from google.genai import errors, types

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
METRICS_FILE = "metrics.csv"

# --------------------------------------------------------------------------
# Simulated cluster (replace these functions with real Prometheus / Slurm
# calls when running inside your own environment)
# --------------------------------------------------------------------------
_rng = random.Random(42)
NODES = [f"gpu-node-{i:02d}" for i in range(1, 5)]
GPUS_PER_NODE = 4
USERS = ["alice", "bob", "chen", "dana", "eli"]
PARTITIONS = ["standard", "scavenger"]

_GPU_STATE = {
    node: [
        {
            "gpu": g,
            "model": "NVIDIA RTX PRO 6000 Blackwell",
            "utilization_pct": _rng.choice([0, 0, 35, 62, 88, 97, 99]),
            "memory_used_gb": round(_rng.uniform(0, 96), 1),
            "memory_total_gb": 96,
            "temperature_c": _rng.randint(38, 86),
            "power_w": _rng.randint(60, 600),
            "power_limit_w": _rng.choice([600, 550, 500]),
        }
        for g in range(GPUS_PER_NODE)
    ]
    for node in NODES
}
for _gpus in _GPU_STATE.values():
    for _g in _gpus:
        _g["power_w"] = min(_g["power_w"], _g["power_limit_w"])
_GPU_STATE["gpu-node-03"][2].update(temperature_c=91, power_w=598, power_limit_w=600, utilization_pct=100)

# Jobs: running jobs never exceed a node's 4 GPUs, and start/elapsed times are consistent.
NOW = datetime(2026, 12, 1, 18, 0)
_free = {n: GPUS_PER_NODE for n in NODES}
_free["gpu-node-03"] = 2          # two GPUs on node-03 are used by an external reservation
_JOBS = []
for j in range(12):
    gpus = _rng.choice([1, 1, 2, 4])
    want_running = _rng.random() < 0.6
    fits = [n for n in NODES if _free[n] >= gpus]
    job = {"job_id": 81200 + j, "user": _rng.choice(USERS), "partition": _rng.choice(PARTITIONS), "gpus": gpus}
    if want_running and fits:
        node = _rng.choice(fits)
        _free[node] -= gpus
        elapsed = _rng.randint(20, 600)
        start = NOW - timedelta(minutes=elapsed)
        job.update(state="RUNNING", node=node, elapsed_min=elapsed, pending_reason=None,
                   submitted=(start - timedelta(minutes=_rng.randint(0, 60))).isoformat(timespec="minutes"))
    else:
        job.update(state="PENDING", node=None, elapsed_min=0,
                   pending_reason="Resources" if not fits else _rng.choice(["Priority", "QOSMaxGRESPerUser"]),
                   submitted=(NOW - timedelta(minutes=_rng.randint(10, 480))).isoformat(timespec="minutes"))
    _JOBS.append(job)

_NODE_HEALTH = {n: {"state": "IDLE+MIXED", "xid_errors_24h": 0, "ecc_errors_24h": 0, "last_reboot": "2026-11-20"} for n in NODES}
_NODE_HEALTH["gpu-node-03"].update(state="MIXED", xid_errors_24h=2, reserved_gpus=2, reservation="maintenance-test (GPUs 0-1)")
_NODE_HEALTH["gpu-node-04"].update(state="DRAIN", ecc_errors_24h=1, drain_reason="ECC error on GPU 1, awaiting reset")


# --------------------------------------------------------------------------
# Tools Gemini can call. Type hints and docstrings become the function
# declarations Gemini sees, so keep them precise.
# --------------------------------------------------------------------------
def get_gpu_metrics(node: str = "all") -> dict:
    """Return current GPU utilization, memory, temperature and power for one node or all nodes.

    Args:
        node: A node name such as "gpu-node-01", or "all" for every node.
    """
    if node == "all":
        return {"nodes": _GPU_STATE}
    if node not in _GPU_STATE:
        return {"error": f"Unknown node '{node}'. Known nodes: {NODES}"}
    return {"node": node, "gpus": _GPU_STATE[node]}


def get_slurm_jobs(state: str = "all", user: str = "all") -> dict:
    """Return Slurm jobs, optionally filtered by state and user.

    Args:
        state: "RUNNING", "PENDING" or "all".
        user: A user name, or "all".
    """
    jobs = [j for j in _JOBS
            if (state == "all" or j["state"] == state.upper())
            and (user == "all" or j["user"] == user)]
    return {"count": len(jobs), "jobs": jobs}


def get_node_health(node: str = "all") -> dict:
    """Return Slurm node state, recent GPU XID/ECC error counts and drain reasons.

    Args:
        node: A node name such as "gpu-node-03", or "all".
    """
    if node == "all":
        return {"nodes": _NODE_HEALTH}
    if node not in _NODE_HEALTH:
        return {"error": f"Unknown node '{node}'. Known nodes: {NODES}"}
    return {"node": node, **_NODE_HEALTH[node]}


TOOLS = [get_gpu_metrics, get_slurm_jobs, get_node_health]

SYSTEM_PROMPT = (
    "You are an operations assistant for an on-prem GPU cluster used for AI/ML research. "
    "Always call the tools to get current data before answering; never guess numbers. "
    "Be concise. Cite node names, GPU indexes and job IDs. When you see a risk "
    "(overheating above 85 C, power at its limit, drained nodes, hardware errors, long pending jobs), "
    "say what it means and suggest one concrete next step for the administrator."
)

DEMO_QUESTIONS = [
    "Give me a one-paragraph health summary of the cluster right now.",
    "Are any GPUs running too hot or at their power limit? What should I do about it?",
    "Why are jobs pending, and how many GPUs would free up if the scavenger jobs were preempted?",
    "Is gpu-node-04 safe to put back into service?",
]


# --------------------------------------------------------------------------
def make_client() -> genai.Client:
    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
    if not use_vertex and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY (from https://aistudio.google.com/apikey) "
                 "or GOOGLE_GENAI_USE_VERTEXAI=true with GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION.")
    # Retry automatically on "busy" or rate-limit errors (429, 5xx) with exponential backoff.
    retry = types.HttpRetryOptions(attempts=6, initial_delay=2.0, max_delay=40.0,
                                   http_status_codes=[429, 500, 502, 503, 504])
    return genai.Client(http_options=types.HttpOptions(retry_options=retry))  # reads the env variables above


def log_metrics(backend: str, question: str, seconds: float, usage) -> None:
    new_file = not os.path.exists(METRICS_FILE)
    with open(METRICS_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "backend", "model", "question", "latency_s",
                        "prompt_tokens", "output_tokens", "total_tokens"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), backend, MODEL, question,
                    round(seconds, 2),
                    getattr(usage, "prompt_token_count", None),
                    getattr(usage, "candidates_token_count", None),
                    getattr(usage, "total_token_count", None)])


def ask(chat, backend: str, question: str) -> str:
    start = time.perf_counter()
    try:
        response = chat.send_message(question)
    except errors.APIError as e:
        hint = {429: "rate limit or free-tier quota reached; wait a minute or try another model",
                503: "the model is busy right now; try again in a few minutes or set GEMINI_MODEL to another model",
                404: "model name not found; check GEMINI_MODEL against the AI Studio model list",
                403: "API key not allowed to use this model; pick a model without the 'Paid' label"}.get(e.code, "")
        return f"  !! API error {e.code}: {e.message}\n  -> {hint}" if hint else f"  !! API error {e.code}: {e.message}"
    elapsed = time.perf_counter() - start
    log_metrics(backend, question, elapsed, response.usage_metadata)
    calls = [c.parts[0].function_call.name
             for c in (response.automatic_function_calling_history or [])
             if c.parts and c.parts[0].function_call]
    tools_used = f"  [tools: {', '.join(calls)}]" if calls else ""
    return f"{response.text}\n  ({elapsed:.1f}s){tools_used}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="run the built-in demo questions and exit")
    args = parser.parse_args()

    client = make_client()
    backend = "vertex-ai" if client.vertexai else "gemini-api"
    chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=TOOLS,
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=8),
        ),
    )
    print(f"GPU ops agent | model: {MODEL} | backend: {backend} | metrics -> {METRICS_FILE}\n")

    if args.demo:
        for q in DEMO_QUESTIONS:
            print(f"> {q}\n{ask(chat, backend, q)}\n")
        return

    print("Ask about GPUs, jobs or node health. Type 'quit' to exit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit"):
            break
        if q:
            print(ask(chat, backend, q))


if __name__ == "__main__":
    main()
