"""
Import a fine-tuned GGUF model into Ollama with the base model's chat template
==============================================================================
mlx_lm.fuse --export-gguf writes only the weights. Tool calling in Ollama depends on
the chat template, so this script copies the TEMPLATE and PARAMETER lines from the
base Ollama model (e.g. llama3.2:3b), points FROM at the fine-tuned GGUF, and runs
`ollama create`, quantizing to q4_K_M so it matches the base model's size and speed.

Usage:
  python make_ollama_model.py --gguf fused_qlora/ggml-model-f16.gguf --name ops-llama32-qlora
"""

import argparse
import os
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gguf", required=True, help="path to the fused fp16 GGUF file")
    p.add_argument("--name", required=True, help="name for the new Ollama model")
    p.add_argument("--base", default="llama3.2:3b", help="Ollama base model to copy the chat template from")
    p.add_argument("--quantize", default="q4_K_M", help="quantization for ollama create ('' to skip)")
    args = p.parse_args()

    gguf = os.path.abspath(args.gguf)
    if not os.path.exists(gguf):
        sys.exit(f"GGUF not found: {gguf}")

    try:
        base_mf = subprocess.run(["ollama", "show", "--modelfile", args.base],
                                 check=True, capture_output=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        sys.exit(f"Could not read the base model's Modelfile. Run: ollama pull {args.base}\n{e}")

    # Keep everything except FROM / ADAPTER lines; point FROM at our GGUF.
    kept = [ln for ln in base_mf.splitlines() if not ln.startswith(("FROM ", "ADAPTER "))]
    modelfile = f"FROM {gguf}\n" + "\n".join(kept) + "\n"
    mf_path = f"Modelfile.{args.name}"
    with open(mf_path, "w") as f:
        f.write(modelfile)
    print(f"Wrote {mf_path} (template copied from {args.base})")

    cmd = ["ollama", "create", args.name, "-f", mf_path]
    if args.quantize:
        cmd += ["--quantize", args.quantize]
    print("Running:", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0 and args.quantize:
        print("Quantized create failed; retrying without quantization (larger, but works).")
        r = subprocess.run(["ollama", "create", args.name, "-f", mf_path])
    if r.returncode == 0:
        print(f"\nDone. Test it with:\n  OLLAMA_MODEL={args.name} python ops_agent.py --demo --backend ollama")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
