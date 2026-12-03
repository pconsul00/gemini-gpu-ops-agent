# GPU Cluster Operations Agent: Gemini vs. Self-Hosted Llama

A Gemini version of my GPU-cluster operations agent. Gemini decides which tools to call
(GPU metrics, Slurm jobs, node health), gets the data, and answers grounded in it, with a
concrete next step for the administrator.

The same code runs on the **Gemini Developer API** (Google AI Studio) or on **Gemini Enterprise Agent Platform** (formerly Vertex AI).
Only environment variables change. Each question's latency and token counts are logged to
`metrics.csv` for comparison with a self-hosted Llama 3.1-70B on vLLM
([benchmark](https://github.com/pconsul00/llama31-70b-inference-capacity-study)).

> All cluster data in this demo is **simulated**, so no real user or institutional data is sent to the API.

## Results (December 3, 2026)

Same 4 questions, same tools, same simulated cluster; 3 runs per model; scored automatically by
`eval_agent.py` (19 checks against ground truth) and verified by reading every answer.

| Model | Health summary | Hot GPUs / power | Pending / scavenger | Node-04 safe? | Overall | Worst run | Avg s/question |
|---|---|---|---|---|---|---|---|
| Gemini 3.5 Flash Lite (Gemini API, free tier) | 58% | 100% | 86% | 75% | **80%** | 65% | 13.6 |
| Llama 3.1 8B (Ollama on a MacBook Air M5, 16 GB) | 42% | 25% | 38% | 75% | **45%** | 35% | 12.9 |

What the tool-call log shows:
- **Gathering the right data is most of the gap.** For the health summary, Gemini called all three tools in every run; Llama called only `get_node_health` in every run, so it never saw the 91 C GPU.
- **Reading the data is the rest.** Even with GPU metrics in hand, Llama flagged only the 85 C GPU and missed the 91 C GPU and both power-limit GPUs (25%). Gemini found all three every time.
- **Gemini made consistent, specific errors:** it counted a standard job (81205) as preemptable scavenger work (3 GPUs instead of 2) in all runs, and in one run it ignored the tool data and invented a healthy cluster. A single good run is not enough evidence; repeated runs and the worst-run score matter.
- **A shared blind spot:** neither model checked running jobs before declaring node-04 unsafe, so both missed job 81200 still on the node. That is a tool-choice gap to fix with tool descriptions or the system prompt.

Next: prompt and tool-description changes, then LoRA vs. QLoRA fine-tuning of Llama 3.2 3B, each measured
with the same evaluation ([FINETUNE.md](FINETUNE.md)).

**Scoring note.** The checks match facts with patterns, so they can mis-score unusual wording. An early
version gave credit for negated or unrelated mentions; the current checks require each fact in context and
ignore negations, and `python eval_agent.py --rescore` re-scores saved answers without calling any model.

## 1. Get a free API key
1. Go to <https://aistudio.google.com/apikey> and sign in with your Google account.
2. Click **Create API key** and copy it.
3. In AI Studio, open the model picker and note a **Flash** model available on your free tier
   (the script defaults to `gemini-3.5-flash`; change it with `GEMINI_MODEL` if needed).

## 2. Install and run
```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export GEMINI_API_KEY="paste-your-key"                    # Windows: set GEMINI_API_KEY=...
# optional: export GEMINI_MODEL="gemini-3.5-flash"

python ops_agent.py --demo     # four built-in questions
python ops_agent.py            # interactive chat
```

Demo questions:
- Give me a one-paragraph health summary of the cluster right now.
- Are any GPUs running too hot or at their power limit? What should I do about it?
- Why are jobs pending, and how many GPUs would free up if the scavenger jobs were preempted?
- Is gpu-node-04 safe to put back into service?

## 3. Run the same code on Gemini Enterprise Agent Platform (formerly Vertex AI)
```bash
gcloud auth application-default login
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
unset GEMINI_API_KEY
python ops_agent.py --demo
```
Set a billing budget alert first. A demo run costs cents.

## Sample output
- [`eval_answers.jsonl`](eval_answers.jsonl): every answer from the results above, with the tools called and each check's result.
- [`eval_results.csv`](eval_results.csv): one row per check; [`results.md`](results.md): the comparison table.

## 4. Compare with self-hosted Llama (Ollama)
The same questions, tools and simulated data run on a self-hosted open model through Ollama.
```bash
# install Ollama from https://ollama.com, start it, then:
ollama pull llama3.1:8b
python ops_agent.py --demo --backend ollama
# optional: OLLAMA_MODEL=llama3.1:70b, or OLLAMA_HOST=http://<server>:11434 for a remote GPU server
```
`metrics.csv` records backend, model, latency and tokens per question for both backends, so
Gemini and Llama are compared on identical work (answer quality, latency, cost per query).

## 5. Evaluation and fine-tuning
- `eval_agent.py` scores answers against ground truth computed from the simulated data
  (4-7 checks per question), repeats runs to measure consistency, and saves every answer.
- [FINETUNE.md](FINETUNE.md): LoRA and QLoRA fine-tuning of Llama 3.2 3B on Apple Silicon
  (MLX), imported into Ollama and compared with the same evaluation.

## Files
| File | Purpose |
|---|---|
| `ops_agent.py` | Agent: simulated cluster, tool functions, Gemini chat with automatic function calling, metrics logging |
| `requirements.txt` | `google-genai` and `ollama` client libraries |
| `eval_agent.py` | Programmatic evaluation (scores, consistency, saved answers) |
| `make_finetune_data.py` | Tool-calling training data from simulated clusters (not the eval cluster) |
| `lora_config.yaml`, `qlora_config.yaml` | MLX training configs |
| `make_ollama_model.py` | Imports a fine-tuned GGUF into Ollama with the base chat template |
| `compare_results.py` | Comparison table across models (`results.md`) |
| `eval_answers.jsonl`, `eval_results.csv`, `results.md` | Results shown above |
| `metrics.csv` | Created on first run (not committed) |
