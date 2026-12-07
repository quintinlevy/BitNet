"""
measure_accuracy.py - Run WinoGrande and ARC-Easy on every model.

How it works:
  - Uses llama.cpp's `llama-perplexity` tool in its benchmark modes:
      WinoGrande : --winogrande       -f data/winogrande-debiased-eval.csv   (1267 questions)
      ARC-Easy   : --multiple-choice  -bf data/arc-easy-validation.bin       (570 questions)
      WikiText-2 : perplexity mode    -f data/wikitext-2-raw/wiki.test.raw    (first WIKI_CHUNKS x 512 tokens)
  - BitNet runs on its own engine (bitnet.cpp, CPU).
  - The comparison models run on the new llama.cpp CUDA build (GPU) to save
    time. Accuracy does not depend on the hardware, only on the model.
  - Saves a summary to results/accuracy.csv and each full log to
    results/accuracy_logs/<model>_<benchmark>.txt
  - If results/accuracy.csv already exists, new results are MERGED into it,
    so you can rerun just some models or just one benchmark.

Run from the repo root (C:\\Users\\levyq\\BitNet) with the bitnet-cpp env active:
    python scripts\\measure_accuracy.py                       # everything
    python scripts\\measure_accuracy.py --bench arc           # only ARC-Easy
    python scripts\\measure_accuracy.py --bench arc --skip-bitnet
    python scripts\\measure_accuracy.py --bench wikitext       # only WikiText-2 perplexity
"""

import argparse
import csv
import math
import re
import subprocess
from pathlib import Path

CTX_SIZE = 512
BITNET_THREADS = 4
TIMEOUT_S = 3600   # safety limit per run (seconds)

# The newer llama.cpp scores each multiple-choice answer as a separate parallel
# sequence, so it needs enough parallel slots (-np) for the largest number of
# answer options, and enough context to hold them all.
NEW_MC_PARALLEL = 8
NEW_MC_CTX = 4096

# WikiText-2: evaluate the first WIKI_CHUNKS chunks of CTX_SIZE (512) tokens each.
# 100 chunks = 51,200 tokens: enough for a stable estimate, and keeps BitNet's
# CPU run to roughly 10 minutes. Set to 0 to use the whole test set (~280 chunks).
WIKI_CHUNKS = 100

OLD_PPL = Path("external/BitNet/build/bin/Release/llama-perplexity.exe")   # bitnet.cpp, CPU
NEW_PPL = Path("external/llama.cpp-cuda/llama-perplexity.exe")             # llama.cpp b13034, GPU

WINOGRANDE = Path("data/winogrande-debiased-eval.csv")
ARC_EASY = Path("data/arc-easy-validation.bin")
WIKITEXT = Path("data/wikitext-2-raw/wiki.test.raw")

# (name, engine, model file, paper ARC-Easy, paper WinoGrande)  -- paper values from Table 1
MODELS = [
    ("bitnet-b1.58-2B",     OLD_PPL, Path("external/BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"), 74.79, 71.90),
    ("llama3.2-1B-f16",     NEW_PPL, Path("models/llama3.2-1b/Llama-3.2-1B-Instruct-f16.gguf"),           63.17, 59.51),
    ("llama3.2-1B-Q4_K_M",  NEW_PPL, Path("models/llama3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf"),        None,  None),
    ("qwen2.5-1.5B-f16",    NEW_PPL, Path("models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-fp16.gguf"),         76.01, 62.83),
    ("qwen2.5-1.5B-Q4_K_M", NEW_PPL, Path("models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf"),       None,  None),
]

RESULTS_DIR = Path("results")
LOG_DIR = RESULTS_DIR / "accuracy_logs"
OUT_CSV = RESULTS_DIR / "accuracy.csv"
FIELDS = ["model",
          "winogrande_acc", "winogrande_err", "winogrande_n", "paper_winogrande",
          "arc_easy_acc", "arc_easy_err", "arc_easy_n", "paper_arc_easy",
          "wikitext_ppl", "wikitext_err", "wikitext_chunks"]

# "Final Winogrande score(1267 tasks): 61.0892 +/- 1.3707"   (newer llama.cpp)
FINAL_WG_RE = re.compile(r"Final Winogrande score\((\d+) tasks\):\s*([\d.]+)\s*\+/-\s*([\d.]+)")
# Per-question WinoGrande line: "<n>  <running accuracy>  <logprob1>  <logprob2>  <answer>  <choice>"
WG_ROW_RE = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+-?[\d.]+\s+-?[\d.]+\s+\d\s+\d\s*$")
# "Final result: 56.0000 +/- 7.0912"   (multiple-choice / ARC)
FINAL_MC_RE = re.compile(r"Final result:\s*([\d.]+)\s*\+/-\s*([\d.]+)")
MC_TASKS_RE = re.compile(r"there are (\d+) tasks in prompt")
# "Final estimate: PPL = 9.1234 +/- 0.05678"   (perplexity)
FINAL_PPL_RE = re.compile(r"Final estimate: PPL = ([\d.]+)\s*\+/-\s*([\d.]+)")


def run(engine: Path, model: Path, bench_args: list, multiple_choice: bool) -> str:
    ctx = CTX_SIZE
    extra = []
    if engine == OLD_PPL:
        extra += ["-t", str(BITNET_THREADS)]
    else:
        extra += ["-ngl", "99"]                       # whole model on the GPU
        if multiple_choice:
            ctx = NEW_MC_CTX
            extra += ["-np", str(NEW_MC_PARALLEL)]
    cmd = [str(engine), "-m", str(model), "-c", str(ctx)] + bench_args + extra
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = proc.communicate(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
    return out.decode("utf-8", errors="replace")


def parse_winogrande(log: str):
    """Return (accuracy %, +/- %, number of questions)."""
    m = FINAL_WG_RE.search(log)
    if m:
        return float(m.group(2)), float(m.group(3)), int(m.group(1))
    # Older engine: no final line, so take the running accuracy on the last question.
    rows = [WG_ROW_RE.match(line) for line in log.splitlines()]
    rows = [r for r in rows if r]
    if not rows:
        return None, None, 0
    n = int(rows[-1].group(1))
    acc = float(rows[-1].group(2))
    p = acc / 100
    err = 100 * math.sqrt(p * (1 - p) / n)   # standard error
    return acc, round(err, 4), n


def parse_mc(log: str):
    """Return (accuracy %, +/- %, number of questions)."""
    m = FINAL_MC_RE.search(log)
    t = MC_TASKS_RE.search(log)
    if not m:
        return None, None, 0
    return float(m.group(1)), float(m.group(2)), int(t.group(1)) if t else 0


def parse_ppl(log: str):
    """Return (perplexity, +/-)."""
    m = FINAL_PPL_RE.search(log)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


def load_existing() -> dict:
    """Read results/accuracy.csv if it exists, keyed by model name."""
    if not OUT_CSV.exists():
        return {}
    with OUT_CSV.open(newline="", encoding="utf-8") as f:
        return {row["model"]: row for row in csv.DictReader(f)}


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=["all", "winogrande", "arc", "wikitext"], default="all")
    parser.add_argument("--skip-bitnet", action="store_true",
                        help="only run the comparison models")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    needed = {"all": (WINOGRANDE, ARC_EASY, WIKITEXT), "winogrande": (WINOGRANDE,),
              "arc": (ARC_EASY,), "wikitext": (WIKITEXT,)}[args.bench]
    for f in needed:
        if not f.exists():
            raise SystemExit(f"Missing dataset: {f}")

    results = load_existing()

    for name, engine, model, paper_arc, paper_wg in MODELS:
        if args.skip_bitnet and engine == OLD_PPL:
            continue
        if not engine.exists() or not model.exists():
            print(f"[skip] {name}: engine or model file not found")
            continue

        row = results.get(name, {"model": name})
        row["paper_winogrande"] = paper_wg
        row["paper_arc_easy"] = paper_arc

        if args.bench in ("all", "winogrande"):
            print(f"{name}: WinoGrande ...")
            log = run(engine, model, ["--winogrande", "-f", str(WINOGRANDE)], multiple_choice=False)
            (LOG_DIR / f"{name}_winogrande.txt").write_text(log, encoding="utf-8")
            acc, err, n = parse_winogrande(log)
            if acc is None:
                print(f"  WARNING: no WinoGrande score for {name}. Check {LOG_DIR}")
            row.update(winogrande_acc=acc, winogrande_err=err, winogrande_n=n)

        if args.bench in ("all", "arc"):
            print(f"{name}: ARC-Easy ...")
            log = run(engine, model, ["--multiple-choice", "-bf", str(ARC_EASY)], multiple_choice=True)
            (LOG_DIR / f"{name}_arc_easy.txt").write_text(log, encoding="utf-8")
            acc, err, n = parse_mc(log)
            if acc is None:
                print(f"  WARNING: no ARC-Easy score for {name}. Check {LOG_DIR}")
            row.update(arc_easy_acc=acc, arc_easy_err=err, arc_easy_n=n)

        if args.bench in ("all", "wikitext"):
            print(f"{name}: WikiText-2 perplexity ...")
            bench = ["-f", str(WIKITEXT)]
            if WIKI_CHUNKS > 0:
                bench += ["--chunks", str(WIKI_CHUNKS)]
            log = run(engine, model, bench, multiple_choice=False)
            (LOG_DIR / f"{name}_wikitext2.txt").write_text(log, encoding="utf-8")
            ppl, err = parse_ppl(log)
            if ppl is None:
                print(f"  WARNING: no perplexity for {name}. Check {LOG_DIR}")
            row.update(wikitext_ppl=ppl, wikitext_err=err, wikitext_chunks=WIKI_CHUNKS or "all")

        results[name] = row

    # Write in the same model order every time
    order = [m[0] for m in MODELS]
    rows = [results[n] for n in order if n in results]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def fmt(v):
        v = as_float(v)
        return "-" if v is None else f"{v:.2f}"

    print()
    header = (f"{'model':<22}{'WinoGrande':>12}{'+/-':>7}{'paper':>8}{'ARC-Easy':>11}{'+/-':>7}{'paper':>8}"
              f"{'Wiki2 PPL':>11}{'+/-':>7}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['model']:<22}{fmt(r.get('winogrande_acc')):>12}{fmt(r.get('winogrande_err')):>7}"
              f"{fmt(r.get('paper_winogrande')):>8}{fmt(r.get('arc_easy_acc')):>11}{fmt(r.get('arc_easy_err')):>7}"
              f"{fmt(r.get('paper_arc_easy')):>8}{fmt(r.get('wikitext_ppl')):>11}{fmt(r.get('wikitext_err')):>7}")
    print(f"\nSaved {OUT_CSV} and logs in {LOG_DIR}")


if __name__ == "__main__":
    main()