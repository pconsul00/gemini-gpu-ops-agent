# Fine-tuning Llama 3.2 3B with LoRA and QLoRA (Apple Silicon, MLX) and testing it in Ollama

Goal: improve the self-hosted agent's tool use and answers, and **measure** the change with
`eval_agent.py`, comparing the same base model three ways:

| Variant | Base weights during training | Ollama model name |
|---|---|---|
| Baseline (no tuning) | none | `llama3.2:3b` |
| LoRA | bf16 (full precision) | `ops-llama32-lora` |
| QLoRA | 4-bit quantized | `ops-llama32-qlora` |

Why 3B and not 8B: on a 16 GB Mac, LoRA on 8B bf16 weights (about 16 GB) does not fit, so a
fair LoRA vs. QLoRA comparison uses the 3B model for both. All three are served by Ollama at the
same q4_K_M quantization, so only the training differs.

**No data leakage:** training uses 200 simulated clusters (seeds 1000-1199) with problems on
random nodes, and question wording different from the four evaluation questions. The evaluation
cluster (seed 42) and its questions are never trained on.

## 0. One-time setup
```bash
source .venv/bin/activate
pip install mlx-lm                      # Apple's MLX fine-tuning library
ollama pull llama3.2:3b                 # baseline model and chat-template source
```
The base models download from Hugging Face on first use (`mlx-community/Llama-3.2-3B-Instruct`
about 6.4 GB, `-4bit` about 1.8 GB). If a download asks for access, run `huggingface-cli login`.

## 1. Baseline score (before tuning)
```bash
OLLAMA_MODEL=llama3.2:3b python eval_agent.py --backend ollama --runs 3
```

## 2. Generate training data
```bash
python make_finetune_data.py --train-clusters 200 --valid-clusters 20
# train: 2200 examples, valid: 220 examples -> data/
```

## 3. Train (keep the logs: they show loss and peak memory)
```bash
mlx_lm.lora --config qlora_config.yaml 2>&1 | tee train_qlora.log
mlx_lm.lora --config lora_config.yaml  2>&1 | tee train_lora.log
```
Run QLoRA first: it needs the least memory. Close other apps for the LoRA run. If you run out
of memory, set `num_layers: 8` or `max_seq_length: 3072` in the config.

## 4. Fuse the adapters and export GGUF
```bash
mlx_lm.fuse --model mlx-community/Llama-3.2-3B-Instruct-4bit --adapter-path adapters_qlora \
            --save-path fused_qlora --dequantize --export-gguf
mlx_lm.fuse --model mlx-community/Llama-3.2-3B-Instruct --adapter-path adapters_lora \
            --save-path fused_lora --export-gguf
```

## 5. Import into Ollama (copies the base model's tool-calling chat template)
```bash
python make_ollama_model.py --gguf fused_qlora/ggml-model-f16.gguf --name ops-llama32-qlora
python make_ollama_model.py --gguf fused_lora/ggml-model-f16.gguf  --name ops-llama32-lora
```

## 6. Evaluate and compare
```bash
OLLAMA_MODEL=ops-llama32-qlora python eval_agent.py --backend ollama --runs 3
OLLAMA_MODEL=ops-llama32-lora  python eval_agent.py --backend ollama --runs 3
python compare_results.py --models llama3.2:3b ops-llama32-lora ops-llama32-qlora llama3.1:8b
```
`compare_results.py` prints the comparison table and saves it to `results.md`.

## What to record for the write-up
- Scores per question and overall, worst run (`results.md`)
- Training time, final validation loss and peak memory for LoRA vs. QLoRA (`train_*.log`)
- Adapter size on disk (`du -sh adapters_lora adapters_qlora`)
- A short note on any check the tuned model still fails, from `eval_answers.jsonl`
