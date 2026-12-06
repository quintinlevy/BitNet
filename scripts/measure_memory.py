"""
measure_memory.py - Measure file size and runtime memory for each model.

How it works:
  1. Runs each model once, briefly (generates 16 tokens), with the same
     context size (2048) for every model.
  2. Reads the memory lines that llama.cpp / bitnet.cpp print while loading:
       - weights  : "... model buffer size = X MiB" / "CPU buffer size = X MiB"
       - kv       : "... KV buffer size = X MiB"       (context memory)
       - compute  : "... compute buffer size = X MiB"  (activations)
       - output   : "... output buffer size = X MiB"   (final logits)
  3. Saves a summary to results/memory.csv and each raw log to
     results/memory_logs/<model>.txt (so you can check the numbers yourself).

Run from the repo root (C:\\Users\\levyq\\BitNet) with the bitnet-cpp env active:
    python scripts\\measure_memory.py
"""

import csv
import re
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings (same for every model so the comparison is fair)
# ---------------------------------------------------------------------------
CTX_SIZE = 2048          # context length -> sets the KV-cache size
N_TOKENS = 16            # we only need the model to load and run briefly
THREADS = 4
PROMPT = "The three primary colors are"
TIMEOUT_S = 600          # safety limit per model (seconds)

OLD_ENGINE = Path("external/BitNet/build/bin/Release/llama-cli.exe")      # bitnet.cpp (Oct 2024)
NEW_ENGINE = Path("external/llama.cpp-cpu/llama-completion.exe")          # llama.cpp b13034 (CPU)

# (name, engine, model file)
MODELS = [
    ("bitnet-b1.58-2B",        OLD_ENGINE, Path("external/BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf")),
    ("llama3.2-1B-f16",        NEW_ENGINE, Path("models/llama3.2-1b/Llama-3.2-1B-Instruct-f16.gguf")),
    ("llama3.2-1B-Q4_K_M",     NEW_ENGINE, Path("models/llama3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf")),
    ("qwen2.5-1.5B-f16",       NEW_ENGINE, Path("models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-fp16.gguf")),
    ("qwen2.5-1.5B-Q4_K_M",    NEW_ENGINE, Path("models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf")),
]

RESULTS_DIR = Path("results")
LOG_DIR = RESULTS_DIR / "memory_logs"

# Matches e.g. "CPU KV buffer size =   150.00 MiB"
BUFFER_RE = re.compile(r"buffer size\s*=\s*([\d.]+)\s*MiB", re.IGNORECASE)


def run_model(engine: Path, model: Path) -> str:
    """Run the model briefly and return everything it printed."""
    cmd = [
        str(engine),
        "-m", str(model),
        "-p", PROMPT,
        "-n", str(N_TOKENS),
        "-c", str(CTX_SIZE),
        "-t", str(THREADS),
        "--temp", "0",
    ]
    if engine == NEW_ENGINE:
        # Newer llama.cpp: turn off the automatic chat mode (-no-cnv) and
        # print full loading details, including the memory lines (-v).
        cmd += ["-no-cnv", "-v"]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,      # if a tool waits for chat input, it gets "end of input" and exits
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,      # the memory lines are printed to stderr; merge them in
    )
    try:
        out, _ = proc.communicate(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()    # keep whatever was printed before the timeout
    return out.decode("utf-8", errors="replace")


def parse_buffers(log: str) -> dict:
    """Add up the memory buffers by category (all values in MiB)."""
    totals = {"weights": 0.0, "kv": 0.0, "compute": 0.0, "output": 0.0}
    for line in log.splitlines():
        match = BUFFER_RE.search(line)
        if not match:
            continue
        mib = float(match.group(1))
        lower = line.lower()
        if "kv" in lower:
            totals["kv"] += mib
        elif "compute" in lower:
            totals["compute"] += mib
        elif "output" in lower:
            totals["output"] += mib
        else:
            totals["weights"] += mib   # model / weight buffers
    return totals


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, engine, model in MODELS:
        if not engine.exists():
            print(f"[skip] {name}: engine not found at {engine}")
            continue
        if not model.exists():
            print(f"[skip] {name}: model not found at {model}")
            continue

        print(f"Running {name} ...")
        log = run_model(engine, model)
        (LOG_DIR / f"{name}.txt").write_text(log, encoding="utf-8")

        buf = parse_buffers(log)
        total = sum(buf.values())
        if total == 0:
            print(f"  WARNING: no memory lines found for {name}. "
                  f"Check {LOG_DIR / (name + '.txt')}")

        rows.append({
            "model": name,
            "engine": engine.parts[1],                     # "BitNet" or "llama.cpp-cpu"
            "file_size_GB": round(model.stat().st_size / 1e9, 3),
            "weights_MiB": round(buf["weights"], 1),
            "kv_MiB": round(buf["kv"], 1),
            "compute_MiB": round(buf["compute"], 1),
            "output_MiB": round(buf["output"], 1),
            "total_runtime_MiB": round(total, 1),
        })

    out_csv = RESULTS_DIR / "memory.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print a readable table
    print()
    header = f"{'model':<22}{'file GB':>9}{'weights':>10}{'KV':>8}{'compute':>9}{'output':>8}{'TOTAL MiB':>11}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['model']:<22}{r['file_size_GB']:>9}{r['weights_MiB']:>10}{r['kv_MiB']:>8}"
              f"{r['compute_MiB']:>9}{r['output_MiB']:>8}{r['total_runtime_MiB']:>11}")
    print(f"\nSaved {out_csv} and raw logs in {LOG_DIR}")


if __name__ == "__main__":
    main()