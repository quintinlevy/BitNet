"""
make_figures.py - Turn the CSVs in results/ into report figures and a summary table.

Reads:
  results/bitnet_threads.csv              BitNet thread sweep (bitnet.cpp, CPU)
  results/cpu_speed_baselines.csv         Llama/Qwen on llama.cpp b13034 (CPU)
  results/cpu_speed_llama_oldengine.csv   Llama on BitNet's older engine (CPU)
  results/gpu_speed_baselines.csv         Llama/Qwen on llama.cpp b13034 (GPU)
  results/memory.csv                      file size + runtime memory
  results/accuracy.csv                    WinoGrande, ARC-Easy, WikiText-2

Writes (to figures/):
  fig1_cpu_threads    tokens/s vs. thread count
  fig2_speed          best ms/token per model, CPU vs. GPU
  fig3_memory         runtime memory breakdown
  fig4_accuracy       WinoGrande + ARC-Easy (with the paper's values)
  fig5_tradeoff       accuracy vs. memory
  fig6_perplexity     WikiText-2 perplexity
  results/summary.md  one table with every key number
Each figure is saved as .png (for slides) and .pdf (for the IEEE report).

Run from the repo root with the bitnet-cpp env active:
    pip install matplotlib        (once)
    python scripts\\make_figures.py
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("results")
FIGURES = Path("figures")

# ---------------------------------------------------------------------------
# Minimal style: matplotlib's default colors, no top/right borders, no grid.
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.figsize": (5, 3.2),
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})

# One fixed order and one default color per model, used in every figure.
MODELS = ["BitNet 2B", "Llama 1B F16", "Llama 1B Q4", "Qwen 1.5B F16", "Qwen 1.5B Q4"]
COLOR = {m: f"C{i}" for i, m in enumerate(MODELS)}

# Values from the paper (Table 1), for reference.
PAPER_MS = {"BitNet 2B": 29, "Llama 1B F16": 48, "Qwen 1.5B F16": 65}
PAPER_WG = {"BitNet 2B": 71.90, "Llama 1B F16": 59.51, "Qwen 1.5B F16": 62.83}
PAPER_ARC = {"BitNet 2B": 74.79, "Llama 1B F16": 63.17, "Qwen 1.5B F16": 76.01}
PAPER_MEM_GB = {"BitNet 2B": 0.4, "Llama 1B F16": 2.0, "Qwen 1.5B F16": 2.6}

# Fallback if results/bitnet_threads.csv was never saved (values from the run on 2026-12-06).
BITNET_THREADS_FALLBACK = {1: 13.81, 2: 15.82, 3: 18.49, 4: 20.12, 6: 18.60, 8: 16.81, 12: 13.99, 16: 13.08}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def label(name: str) -> str:
    """Map any file/model name to one of the five short labels."""
    n = name.lower()
    if "bitnet" in n:
        return "BitNet 2B"
    q4 = "q4" in n
    if "llama" in n:
        return "Llama 1B Q4" if q4 else "Llama 1B F16"
    if "qwen" in n:
        return "Qwen 1.5B Q4" if q4 else "Qwen 1.5B F16"
    return name


def read_csv(path: Path) -> list:
    """Read a CSV; utf-8-sig handles the marker PowerShell adds at the start of files."""
    if not path.exists():
        print(f"[missing] {path}")
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [row for row in csv.DictReader(f) if any(row.values())]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"saved figures/{name}.png/.pdf")


def bench_by_threads(rows: list) -> dict:
    """{model label: {threads: tokens/s}} from a llama-bench CSV."""
    out = {}
    for r in rows:
        t, ts = num(r.get("n_threads")), num(r.get("avg_ts"))
        if t is None or ts is None:
            continue
        out.setdefault(label(r.get("model_filename", "")), {})[int(t)] = ts
    return out


# ---------------------------------------------------------------------------
# Load everything
# ---------------------------------------------------------------------------
bitnet = bench_by_threads(read_csv(RESULTS / "bitnet_threads.csv")).get("BitNet 2B")
if not bitnet:
    print("  using recorded BitNet thread-sweep values instead")
    bitnet = BITNET_THREADS_FALLBACK
cpu_new = bench_by_threads(read_csv(RESULTS / "cpu_speed_baselines.csv"))
cpu_old = bench_by_threads(read_csv(RESULTS / "cpu_speed_llama_oldengine.csv"))
gpu = {label(r["model_filename"]): num(r["avg_ts"]) for r in read_csv(RESULTS / "gpu_speed_baselines.csv")}
memory = {label(r["model"]): r for r in read_csv(RESULTS / "memory.csv")}
accuracy = {label(r["model"]): r for r in read_csv(RESULTS / "accuracy.csv")}

present = [m for m in MODELS if m == "BitNet 2B" or m in cpu_new or m in memory or m in accuracy]


def best_ms(sweep: dict):
    """Fastest ms/token in a {threads: tokens/s} sweep, and the thread count that gave it."""
    if not sweep:
        return None, None
    t = max(sweep, key=sweep.get)
    return 1000 / sweep[t], t


def weights_kv_gb(m: str):
    r = memory.get(m)
    if not r:
        return None
    return (num(r["weights_MiB"]) + num(r["kv_MiB"])) * 1.048576 / 1000   # MiB -> GB


def avg_acc(m: str):
    r = accuracy.get(m)
    if not r:
        return None
    vals = [num(r.get("winogrande_acc")), num(r.get("arc_easy_acc"))]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------------------
# Fig 1: tokens/s vs. thread count (CPU).
#   Color      = model.
#   Line style = engine: solid = current llama.cpp (b13034),
#                        dashed = BitNet's engine (bitnet.cpp, paper era).
# BitNet itself only runs on BitNet's engine, so its line is dashed too.
# ---------------------------------------------------------------------------
from matplotlib.lines import Line2D

fig, ax = plt.subplots()
for m in MODELS:
    if m == "BitNet 2B":
        runs = [(bitnet, "--")]
    else:
        runs = [(cpu_new.get(m), "-"), (cpu_old.get(m), "--")]
    for sweep, ls in runs:
        if sweep:
            xs = sorted(sweep)
            ax.plot(xs, [sweep[x] for x in xs], marker="o", ms=3, ls=ls, color=COLOR[m])
ax.set_xlabel("CPU threads")
ax.set_ylabel("Generation speed (tokens/s)")
ax.set_xticks(sorted(set(bitnet) | {t for s in cpu_new.values() for t in s}))

# Legend 1: one colored patch per model. Legend 2: what the line styles mean.
model_handles = [Line2D([], [], color=COLOR[m], marker="o", ms=3, ls="none", label=m)
                 for m in MODELS if m == "BitNet 2B" or m in cpu_new]
style_handles = [Line2D([], [], color="black", ls="-", label="llama.cpp b13034"),
                 Line2D([], [], color="black", ls="--", label="BitNet's engine (bitnet.cpp)")]
first = ax.legend(handles=model_handles, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
ax.add_artist(first)
ax.legend(handles=style_handles, fontsize=7, loc="lower left", bbox_to_anchor=(1, 0), handlelength=2.5)
save(fig, "fig1_cpu_threads")

# ---------------------------------------------------------------------------
# Fig 2: best ms/token per model, CPU vs. GPU (lower is better).
# ---------------------------------------------------------------------------
fig, ax = plt.subplots()
x = range(len(present))
w = 0.38
cpu_ms = [best_ms(bitnet if m == "BitNet 2B" else cpu_new.get(m, {}))[0] for m in present]
gpu_ms = [1000 / gpu[m] if gpu.get(m) else None for m in present]
ax.bar([i - w / 2 for i in x], [v or 0 for v in cpu_ms], w, label="CPU (best thread count)")
ax.bar([i + w / 2 for i in x], [v or 0 for v in gpu_ms], w, label="GPU (RTX 5060 Laptop)")
for i, m in enumerate(present):
    if m in PAPER_MS:
        ax.plot(i - w / 2, PAPER_MS[m], marker="_", ms=14, mew=1.5, color="black",
                label="Paper (CPU)" if i == 0 else None)
    if gpu_ms[i] is None:
        ax.text(i + w / 2, 0.5, "n/a", ha="center", va="bottom", fontsize=7)
ax.set_xticks(list(x))
ax.set_xticklabels(present, rotation=20, ha="right")
ax.set_ylabel("Latency (ms/token)")
ax.legend(fontsize=7)
save(fig, "fig2_speed")

# ---------------------------------------------------------------------------
# Fig 3: runtime memory breakdown (stacked).
# BitNet's weights are split into the ternary part and its 16-bit embedding table
# (hatched), so the report's non-embedding figure lines up with the ternary part.
# ---------------------------------------------------------------------------
BITNET_EMBED_GB = 128256 * 2560 * 2 / 1e9     # vocab x hidden size x 2 bytes (16-bit) = 0.66 GB
MIB_TO_GB = 1.048576 / 1000

fig, ax = plt.subplots()
mem_models = [m for m in MODELS if m in memory]
weights = [num(memory[m]["weights_MiB"]) * MIB_TO_GB for m in mem_models]
embed = [BITNET_EMBED_GB if m == "BitNet 2B" else 0.0 for m in mem_models]
other_w = [w - e for w, e in zip(weights, embed)]
kv = [num(memory[m]["kv_MiB"]) * MIB_TO_GB for m in mem_models]
buf = [((num(memory[m]["compute_MiB"]) or 0) + (num(memory[m]["output_MiB"]) or 0)) * MIB_TO_GB
       for m in mem_models]

x = range(len(mem_models))
bottom = [0.0] * len(mem_models)
ax.bar(x, other_w, color="C0", label="Weights")
bottom = other_w[:]
if any(embed):
    ax.bar(x, embed, bottom=bottom, color="C0", hatch="////", edgecolor="white", linewidth=0,
           label="Embedding table (BitNet, 16-bit)")
    bottom = [b + e for b, e in zip(bottom, embed)]
ax.bar(x, kv, bottom=bottom, color="C1", label="KV cache")
bottom = [b + k for b, k in zip(bottom, kv)]
ax.bar(x, buf, bottom=bottom, color="C2", label="Buffers")

for i, m in enumerate(mem_models):
    if m in PAPER_MEM_GB:
        ax.plot(i, PAPER_MEM_GB[m], marker="_", ms=14, mew=1.5, color="black",
                label="Report (non-embedding)" if i == 0 else None)
ax.set_ylabel("Memory (GB)")
ax.set_xticks(list(x))
ax.set_xticklabels(mem_models, rotation=20, ha="right")
ax.legend(fontsize=7)
save(fig, "fig3_memory")

# ---------------------------------------------------------------------------
# Fig 4: accuracy (WinoGrande, ARC-Easy) with standard-error bars and paper values.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots()
acc_models = [m for m in MODELS if m in accuracy]
x = range(len(acc_models))
for j, (bench, col, paper) in enumerate([("WinoGrande", "winogrande", PAPER_WG),
                                         ("ARC-Easy", "arc_easy", PAPER_ARC)]):
    pos = [i + (j - 0.5) * w for i in x]
    vals = [num(accuracy[m].get(f"{col}_acc")) or 0 for m in acc_models]
    errs = [num(accuracy[m].get(f"{col}_err")) or 0 for m in acc_models]
    ax.bar(pos, vals, w, yerr=errs, capsize=2, error_kw={"lw": 0.8}, label=bench)
    for p, m in zip(pos, acc_models):
        if m in paper:
            ax.plot(p, paper[m], marker="_", ms=10, mew=1.5, color="black",
                    label="Paper" if (j == 0 and m == acc_models[0]) else None)
ax.set_xticks(list(x))
ax.set_xticklabels(acc_models, rotation=20, ha="right")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(40, 80)
ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig4_accuracy")

# ---------------------------------------------------------------------------
# Fig 5: trade-off -- average accuracy vs. memory (up and to the left is better).
# ---------------------------------------------------------------------------
fig, ax = plt.subplots()
for m in MODELS:
    gb, acc = weights_kv_gb(m), avg_acc(m)
    if gb is None or acc is None:
        continue
    ax.scatter(gb, acc, color=COLOR[m], s=25)
    offset = (5, -9) if m == "Llama 1B Q4" else (5, 3)    # keep the two Q4 labels apart
    ax.annotate(m, (gb, acc), xytext=offset, textcoords="offset points", fontsize=7)
ax.set_xlabel("Memory: weights + KV cache (GB)")
ax.set_ylabel("Avg. accuracy, WinoGrande & ARC-Easy (%)")
ax.set_xlim(left=0)
save(fig, "fig5_tradeoff")

# ---------------------------------------------------------------------------
# Fig 6: WikiText-2 perplexity (lower is better; only compare within a family).
# ---------------------------------------------------------------------------
ppl_models = [m for m in MODELS if m in accuracy and num(accuracy[m].get("wikitext_ppl"))]
if ppl_models:
    fig, ax = plt.subplots()
    ax.bar(ppl_models,
           [num(accuracy[m]["wikitext_ppl"]) for m in ppl_models],
           yerr=[num(accuracy[m].get("wikitext_err")) or 0 for m in ppl_models],
           capsize=2, error_kw={"lw": 0.8}, color=[COLOR[m] for m in ppl_models])
    ax.set_ylabel("WikiText-2 perplexity")
    ax.set_xticks(range(len(ppl_models)))
    ax.set_xticklabels(ppl_models, rotation=20, ha="right")
    save(fig, "fig6_perplexity")

# ---------------------------------------------------------------------------
# Summary table (markdown) with the paper's numbers alongside.
# ---------------------------------------------------------------------------
def f(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


lines = [
    "| Model | CPU ms/token (best, threads) | Paper ms/token | GPU ms/token | File GB | Weights+KV GB "
    "| Paper non-emb. GB | WinoGrande | Paper | ARC-Easy | Paper | WikiText-2 PPL |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for m in present:
    ms, t = best_ms(bitnet if m == "BitNet 2B" else cpu_new.get(m, {}))
    a = accuracy.get(m, {})
    mem = memory.get(m, {})
    lines.append(
        f"| {m} | {f(ms)} ({t}) | {PAPER_MS.get(m, '-')} | {f(1000 / gpu[m]) if gpu.get(m) else '-'} "
        f"| {f(num(mem.get('file_size_GB')), 2)} | {f(weights_kv_gb(m), 2)} | {PAPER_MEM_GB.get(m, '-')} "
        f"| {f(num(a.get('winogrande_acc')), 2)} | {PAPER_WG.get(m, '-')} "
        f"| {f(num(a.get('arc_easy_acc')), 2)} | {PAPER_ARC.get(m, '-')} "
        f"| {f(num(a.get('wikitext_ppl')), 2)} |"
    )
(RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("saved results/summary.md")
print()
print("\n".join(lines))