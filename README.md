# GPU Cluster Operations Agent on Gemini

A Gemini version of my GPU-cluster operations agent. Gemini decides which tools to call
(GPU metrics, Slurm jobs, node health), gets the data, and answers grounded in it, with a
concrete next step for the administrator.

The same code runs on the **Gemini Developer API** (Google AI Studio) or on **Vertex AI**.
Only environment variables change. Each question's latency and token counts are logged to
`metrics.csv` for comparison with a self-hosted Llama 3.1-70B on vLLM
([benchmark](https://github.com/pconsul00/llama31-70b-inference-capacity-study)).

> All cluster data in this demo is **simulated**, so no real user or institutional data is sent to the API.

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

## 3. Run the same code on Vertex AI (later, with billing on)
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
See [`output.txt`](output.txt) for a full run of the four demo questions. Gemini picks the
right tools, cites node, GPU and job IDs, flags the overheating GPU and the drained node,
and gives a concrete next step for each.

## 4. Compare with self-hosted Llama
`metrics.csv` records backend, model, latency and tokens per question. Run the same questions
against Llama 3.1-70B on vLLM and compare latency, answer quality and cost per query.

## Files
| File | Purpose |
|---|---|
| `ops_agent.py` | Agent: simulated cluster, tool functions, Gemini chat with automatic function calling, metrics logging |
| `requirements.txt` | `google-genai` SDK |
| `output.txt` | Sample run of the demo questions |
| `metrics.csv` | Created on first run (not committed) |
