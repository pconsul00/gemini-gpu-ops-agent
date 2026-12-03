"""
GPU Cluster Operations Agent on Gemini
======================================
A Gemini version of an MCP-style GPU cluster operations agent. Gemini calls
Python "tools" that return GPU, Slurm job and node-health data, then answers
grounded in that data.

All cluster data here is SIMULATED (seeded random numbers), so no real
university or user data is ever sent to the API.

Same questions, tools and data on three backends:
  * Gemini Developer API (Google AI Studio, free tier):  set GEMINI_API_KEY
  * Vertex AI (Google Cloud, billing on):                set GOOGLE_GENAI_USE_VERTEXAI=true,
                                                          GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION
  * Self-hosted Llama via Ollama on your own machine:    --backend ollama  (OLLAMA_MODEL, default llama3.1:8b)

Every question is logged to metrics.csv (backend, model, latency, token counts)
so Gemini and self-hosted Llama can be compared on identical work.

Usage:
  python ops_agent.py                 # interactive chat
  python ops_agent.py --demo          # run the built-in demo questions on Gemini
  python ops_agent.py --demo --backend ollama   # same questions on local Llama
"""

import argparse
import csv
import functools
import json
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
NODES = [f"gpu-node-{i:02d}" for i in range(1, 5)]
GPUS_PER_NODE = 4
USERS = ["alice", "bob", "chen", "dana", "eli"]
PARTITIONS = ["standard", "scavenger"]
NOW = datetime(2026, 12, 1, 18, 0)


def build_cluster(seed: int = 42):
    """Build a simulated cluster. Seed 42 is the fixed evaluation cluster (problems on node-03
    and node-04). Any other seed moves the problems to random nodes and GPUs, which is how
    fine-tuning data is generated without copying the evaluation cluster."""
    rng = random.Random(seed)
    gpu_state = {
        node: [
            {
                "gpu": g,
                "model": "NVIDIA RTX PRO 6000 Blackwell",
                "utilization_pct": rng.choice([0, 0, 35, 62, 88, 97, 99]),
                "memory_used_gb": round(rng.uniform(0, 96), 1),
                "memory_total_gb": 96,
                "temperature_c": rng.randint(38, 86),
                "power_w": rng.randint(60, 600),
                "power_limit_w": rng.choice([600, 550, 500]),
            }
            for g in range(GPUS_PER_NODE)
        ]
        for node in NODES
    }
    for gpus in gpu_state.values():
        for g in gpus:
            g["power_w"] = min(g["power_w"], g["power_limit_w"])

    if seed == 42:
        hot_node, hot_gpu, resv_node, drain_node, ecc_gpu = "gpu-node-03", 2, "gpu-node-03", "gpu-node-04", 1
    else:
        arng = random.Random(seed + 100_000)          # separate stream for problem placement
        hot_node, resv_node = arng.choice(NODES), arng.choice(NODES)
        hot_gpu, ecc_gpu = arng.randrange(GPUS_PER_NODE), arng.randrange(GPUS_PER_NODE)
        drain_node = arng.choice([n for n in NODES if n != hot_node])
    gpu_state[hot_node][hot_gpu].update(temperature_c=91 if seed == 42 else random.Random(seed).randint(87, 95),
                                        power_w=598, power_limit_w=600, utilization_pct=100)

    # Jobs: running jobs never exceed a node's 4 GPUs, and start/elapsed times are consistent.
    free = {n: GPUS_PER_NODE for n in NODES}
    free[resv_node] = 2          # two GPUs on this node are used by an external reservation
    jobs = []
    for j in range(12):
        gpus = rng.choice([1, 1, 2, 4])
        want_running = rng.random() < 0.6
        fits = [n for n in NODES if free[n] >= gpus]
        job = {"job_id": 81200 + j, "user": rng.choice(USERS), "partition": rng.choice(PARTITIONS), "gpus": gpus}
        if want_running and fits:
            node = rng.choice(fits)
            free[node] -= gpus
            elapsed = rng.randint(20, 600)
            start = NOW - timedelta(minutes=elapsed)
            job.update(state="RUNNING", node=node, elapsed_min=elapsed, pending_reason=None,
                       submitted=(start - timedelta(minutes=rng.randint(0, 60))).isoformat(timespec="minutes"))
        else:
            job.update(state="PENDING", node=None, elapsed_min=0,
                       pending_reason="Resources" if not fits else rng.choice(["Priority", "QOSMaxGRESPerUser"]),
                       submitted=(NOW - timedelta(minutes=rng.randint(10, 480))).isoformat(timespec="minutes"))
        jobs.append(job)

    health = {n: {"state": "IDLE+MIXED", "xid_errors_24h": 0, "ecc_errors_24h": 0, "last_reboot": "2026-11-20"} for n in NODES}
    health[hot_node].update(state="MIXED", xid_errors_24h=2)
    health[resv_node].update(reserved_gpus=2, reservation=f"maintenance-test (GPUs 0-1)")
    if resv_node != hot_node:
        health[resv_node]["state"] = "MIXED"
    health[drain_node].update(state="DRAIN", ecc_errors_24h=1, drain_reason=f"ECC error on GPU {ecc_gpu}, awaiting reset")
    return gpu_state, jobs, health


def use_cluster(seed: int = 42) -> None:
    """Switch the tools to the simulated cluster for this seed."""
    global _GPU_STATE, _JOBS, _NODE_HEALTH
    _GPU_STATE, _JOBS, _NODE_HEALTH = build_cluster(seed)


_GPU_STATE, _JOBS, _NODE_HEALTH = build_cluster(42)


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
# Backends. Each agent exposes
#   send(question) -> (text, tools_called, prompt_tokens, output_tokens, thinking_tokens)
# --------------------------------------------------------------------------
class QuotaExhausted(RuntimeError):
    """Daily quota is used up: no point asking the remaining questions."""


class GeminiAgent:
    """Gemini via the Gemini Developer API (AI Studio) or Vertex AI, with automatic function calling."""

    def __init__(self):
        use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
        if not use_vertex and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            sys.exit("Set GEMINI_API_KEY (from https://aistudio.google.com/apikey) "
                     "or GOOGLE_GENAI_USE_VERTEXAI=true with GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION.")
        # Retry automatically on "busy" server errors (5xx) with exponential backoff.
        # 429 (quota) is handled in send(): per-minute limits get one wait-and-retry, daily limits stop at once.
        retry = types.HttpRetryOptions(attempts=6, initial_delay=2.0, max_delay=40.0,
                                       http_status_codes=[500, 502, 503, 504])
        # Keep a reference on self: if the Client is garbage-collected, it closes its HTTP connection.
        self.client = genai.Client(http_options=types.HttpOptions(retry_options=retry))  # reads the env variables
        self.backend = "vertex-ai" if self.client.vertexai else "gemini-api"
        self.model = MODEL
        self._calls = []
        self.chat = self.client.chats.create(
            model=MODEL,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[self._record(f) for f in TOOLS],
                temperature=0.2,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=8),
            ),
        )

    def _record(self, fn):
        """Wrap a tool so every call Gemini makes is recorded. functools.wraps keeps the name,
        docstring and signature, so Gemini sees exactly the same tool description."""
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            self._calls.append(fn.__name__)
            return fn(*args, **kwargs)
        return wrapper

    def send(self, question):
        self._calls = []
        try:
            try:
                r = self.chat.send_message(question)
            except errors.APIError as e:
                if e.code == 429 and "per day" not in str(e).lower():
                    time.sleep(30)               # per-minute limit: wait once, then retry
                    r = self.chat.send_message(question)
                else:
                    raise
        except errors.APIError as e:
            if e.code == 429 and "per day" in str(e).lower():
                raise QuotaExhausted("Daily free-tier request limit reached for this model. It resets at "
                                     "midnight Pacific time; or set GEMINI_MODEL to another free model, "
                                     "or enable billing.") from None
            hint = {429: "rate limit or free-tier quota reached; wait a minute or try another model",
                    503: "the model is busy right now; try again in a few minutes or set GEMINI_MODEL to another model",
                    404: "model name not found; check GEMINI_MODEL against the AI Studio model list",
                    403: "API key not allowed to use this model; pick a model without the 'Paid' label"}.get(e.code, "")
            raise RuntimeError(f"API error {e.code}: {e.message}" + (f"\n  -> {hint}" if hint else "")) from None
        calls = list(self._calls)   # recorded by the tool wrappers as Gemini called them
        u = r.usage_metadata
        return (r.text, calls, getattr(u, "prompt_token_count", None),
                getattr(u, "candidates_token_count", None), getattr(u, "thoughts_token_count", None) or 0)


class OllamaAgent:
    """Self-hosted open model (default Llama 3.1 8B) via a local Ollama server, with a manual tool-calling loop."""

    def __init__(self):
        try:
            import ollama
        except ImportError:
            sys.exit("Install the Ollama client: pip install ollama")
        self.backend = "ollama"
        self.model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
        # timeout: never wait forever on a stuck generation
        self.client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                                    timeout=float(os.environ.get("OLLAMA_TIMEOUT", "180")))
        # num_ctx: room for the prompt + tool results (Ollama's default window is small);
        # num_predict: cap answer length so a looping model stops.
        self.options = {"temperature": 0.2,
                        "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "8192")),
                        "num_predict": int(os.environ.get("OLLAMA_NUM_PREDICT", "1024"))}
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tool_map = {f.__name__: f for f in TOOLS}
        try:
            self.client.show(self.model)
        except Exception:
            sys.exit(f"Ollama is not running or model '{self.model}' is missing. "
                     f"Start the Ollama app, then run: ollama pull {self.model}")

    def send(self, question):
        self.messages.append({"role": "user", "content": question})
        calls, p_tok, o_tok = [], 0, 0
        for _ in range(8):  # same tool-call budget as the Gemini backend
            try:
                r = self.client.chat(model=self.model, messages=self.messages, tools=TOOLS,
                                     options=self.options)
            except Exception as e:  # timeouts, connection errors
                raise RuntimeError(f"Ollama call failed or timed out: {type(e).__name__}: {e}") from None
            p_tok += r.prompt_eval_count or 0
            o_tok += r.eval_count or 0
            self.messages.append(r.message)
            if not r.message.tool_calls:
                return r.message.content or "", calls, p_tok, o_tok, 0
            for tc in r.message.tool_calls:
                name, fn_args = tc.function.name, dict(tc.function.arguments or {})
                calls.append(name)
                fn = self.tool_map.get(name)
                try:
                    result = fn(**fn_args) if fn else {"error": f"unknown tool {name}"}
                except TypeError as e:
                    result = {"error": f"bad arguments for {name}: {e}"}
                self.messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
        return "(stopped: too many tool calls)", calls, p_tok, o_tok, 0


# --------------------------------------------------------------------------
RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def log_metrics(agent, question, seconds, p_tok, o_tok, t_tok, ok=True):
    """One row per question. thinking_tokens = hidden reasoning tokens (billed as output by Gemini)."""
    new_file = not os.path.exists(METRICS_FILE)
    with open(METRICS_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run_id", "timestamp", "backend", "model", "question", "ok", "latency_s",
                        "prompt_tokens", "output_tokens", "thinking_tokens", "total_tokens"])
        total = sum(x or 0 for x in (p_tok, o_tok, t_tok)) if ok else None
        w.writerow([RUN_ID, datetime.now().isoformat(timespec="seconds"), agent.backend, agent.model, question,
                    ok, round(seconds, 2), p_tok, o_tok, t_tok, total])


def ask(agent, question):
    start = time.perf_counter()
    try:
        text, calls, p_tok, o_tok, t_tok = agent.send(question)
    except QuotaExhausted:
        log_metrics(agent, question, time.perf_counter() - start, None, None, None, ok=False)
        raise
    except RuntimeError as e:
        log_metrics(agent, question, time.perf_counter() - start, None, None, None, ok=False)
        return f"  !! {e}"
    elapsed = time.perf_counter() - start
    log_metrics(agent, question, elapsed, p_tok, o_tok, t_tok)
    tools_used = f"  [tools: {', '.join(calls)}]" if calls else "  [no tools called]"
    think = f" + {t_tok} thinking" if t_tok else ""
    return f"{text}\n  ({elapsed:.1f}s, {p_tok} in / {o_tok} out{think} tokens){tools_used}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="run the built-in demo questions and exit")
    parser.add_argument("--backend", choices=["gemini", "ollama"], default="gemini",
                        help="gemini (Gemini API / Vertex AI) or ollama (local Llama)")
    args = parser.parse_args()

    agent = GeminiAgent() if args.backend == "gemini" else OllamaAgent()
    print(f"GPU ops agent | model: {agent.model} | backend: {agent.backend} | metrics -> {METRICS_FILE}\n")

    if args.demo:
        for q in DEMO_QUESTIONS:
            try:
                print(f"> {q}\n{ask(agent, q)}\n", flush=True)
            except QuotaExhausted as e:
                print(f"> {q}\n  !! {e}\n  Stopping the demo run.", flush=True)
                break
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
            try:
                print(ask(agent, q))
            except QuotaExhausted as e:
                print(f"  !! {e}")
                break


if __name__ == "__main__":
    main()
