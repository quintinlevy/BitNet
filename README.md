# Reproducing BitNet b1.58 2B4T on Common Hardware

ECE 4501 (ML Hardware–Software Co-Design), University of Virginia — final project by Quintin Levy.

This repository reproduces the efficiency and accuracy claims of the
[BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285) on a
newer laptop CPU, and compares BitNet against 16-bit and 4-bit (Q4_K_M) versions of
Llama 3.2 1B and Qwen2.5 1.5B on CPU and GPU.

It contains the measurement and plotting scripts, the raw results, and the setup
steps needed to rebuild the environment. Model files and third-party code are not
included (see [Setup](#setup)).

## Research questions

1. **RQ1:** Do BitNet's reported advantages over 16-bit models reproduce on a newer laptop CPU?
2. **RQ2:** Does BitNet outperform standard 4-bit post-training-quantized models?
3. **RQ3:** How does BitNet on a CPU compare to 4-bit models on a discrete GPU?

## Summary of results

| Model | CPU ms/token (best, threads) | Report ms/token | GPU ms/token | File GB | Weights+KV GB | Report non-emb. GB | WinoGrande | Report | ARC-Easy | Report | WikiText-2 PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BitNet b1.58 2B | 46.7 (6) | 29 | – | 1.19 | 1.34 | 0.4 | 71.98 | 71.90 | 68.42 | 74.79 | 17.84 |
| Llama 3.2 1B F16 | 32.6 (12) | 48 | 9.4 | 2.48 | 2.54 | 2.0 | 63.22 | 59.51 | 58.60 | 63.17 | 15.14 |
| Llama 3.2 1B Q4_K_M | 14.0 (12) | – | 3.6 | 0.81 | 0.87 | – | 63.14 | – | 60.18 | – | 15.64 |
| Qwen2.5 1.5B F16 | 41.8 (12) | 65 | 12.1 | 3.56 | 3.61 | 2.6 | 64.33 | 62.83 | 66.32 | 76.01 | 10.33 |
| Qwen2.5 1.5B Q4_K_M | 18.7 (12) | – | 4.6 | 1.12 | 1.17 | – | 62.83 | – | 61.58 | – | 10.77 |

Key findings:

- **Accuracy reproduces.** BitNet scored 71.98% on WinoGrande (report: 71.90%) and beat every baseline, including both 4-bit models, on WinoGrande and ARC-Easy.
- **Memory advantage is smaller than reported.** Counting all weights plus the KV cache, BitNet uses 1.9–2.7× less memory than the 16-bit baselines (report: 5–6.5×, non-embedding only), and 1.1–1.5× *more* than the 4-bit models. Its 16-bit embedding table (~0.66 GB) is more than half of its weight memory.
- **Speed does not reproduce on this machine.** BitNet's best CPU latency was 46.7 ms/token (report: 29 ms). The 16-bit baselines on a current llama.cpp were faster than BitNet; on the same (older) engine, BitNet was only ~1.16× faster than 16-bit Llama (report: ~1.66×).
- **The GPU runs the baselines 4–13× faster** than BitNet on the CPU.

See `results/summary.md` and the figures in `figures/` for details.

## Repository layout

```
.
├── README.md
├── requirements.txt          Python packages for this repo's own scripts
├── environment-freeze.txt    Exact package versions of the bitnet-cpp environment
├── scripts/
│   ├── dev-shell.ps1         Sets up a 64-bit Visual Studio + conda terminal
│   ├── measure_memory.py     File size and runtime memory for every model
│   ├── measure_accuracy.py   WinoGrande, ARC-Easy, and WikiText-2 perplexity
│   └── make_figures.py       Figures (PNG + PDF) and results/summary.md
├── results/                  Raw CSVs, logs, and summary.md
├── figures/                  Generated figures
├── external/                 (ignored) bitnet.cpp clone and llama.cpp builds
├── models/                   (ignored) GGUF model files
└── data/                     (ignored) benchmark datasets
```

## Hardware and software

| Component | Version |
|---|---|
| CPU | Intel Core Ultra 7 255H (6P + 8E + 2LP-E cores, no Hyper-Threading, 16 threads) |
| RAM | 16 GB LPDDR5-7467 |
| GPU | NVIDIA GeForce RTX 5060 Laptop, 8 GB |
| OS | Windows 26H2 |
| BitNet engine | [bitnet.cpp](https://github.com/microsoft/BitNet) commit `404980e`, static build, Clang 19.1.5 (x86_64) |
| Baseline engine | [llama.cpp](https://github.com/ggml-org/llama.cpp) release `b13034` (CPU and CUDA 13.5 builds), Clang 22.1.8 |
| Build tools | Build Tools for Visual Studio 2022 (17.14), CMake 3.31.6 |
| Python | 3.11.18 (conda env `bitnet-cpp`, from conda-forge) |

The technical report measured CPU latency on an Intel Core i7-13800H (Raptor Lake,
Hyper-Threading, 20 threads) with 8 threads.

## Setup

All commands are PowerShell, run from the repo root unless noted.

### 1. Tools

- Git
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- Build Tools for Visual Studio 2022 with:
  - Desktop development with C++
  - C++ Clang Compiler for Windows
  - MSBuild support for LLVM (clang-cl) toolset
  - C++ CMake tools for Windows

### 2. Python environment

```powershell
conda create -n bitnet-cpp -c conda-forge --override-channels python=3.11 -y
conda activate bitnet-cpp
python -m pip install -r requirements.txt
```

### 3. Developer terminal (64-bit)

Open a **regular** PowerShell (not "Developer PowerShell for VS 2022", which starts
in 32-bit mode) and run:

```powershell
. .\scripts\dev-shell.ps1
```

Check that `clang --version` reports `Target: x86_64-pc-windows-msvc`.

### 4. Build bitnet.cpp (pinned to `404980e`)

The latest bitnet.cpp commit at the time (`0b341e5`) built but produced incorrect,
repetitive output on Windows (the model's I2_S weights were reported as `Q1_0`), so
the report-era commit is used instead.

```powershell
cd external
git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet
git checkout 404980e
git submodule update --init --recursive
pip install -r requirements.txt
hf download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T
```

**Patch:** add `#include <chrono>` to the `#include` block of these four files in
`3rdparty/llama.cpp` (they use `std::chrono` without including it, which fails with
MSVC Build Tools 17.14; this is a known issue listed in the bitnet.cpp README FAQ):

- `common/common.cpp`
- `common/log.cpp`
- `examples/perplexity/perplexity.cpp`
- `examples/imatrix/imatrix.cpp`

**Build (static):** at the latest commit, the default shared-library (DLL) build
failed on Windows with `undefined symbol: quantize_i2_s`. A static build fixed this,
and the same static build was used for all results here:

```powershell
python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s   # generates kernels; the build step may fail
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build --config Release
```

Check that `build\bin\Release\llama-cli.exe` exists, then test:

```powershell
python run_inference.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -p "The three primary colors are" -n 50 -t 8
```

The load log should show `model ftype = I2_S - 2 bpw ternary` and the output should be coherent.

### 5. llama.cpp (baselines)

From the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), release
`b13034`, download and unzip into `external/`:

- `llama-b13034-bin-win-cpu-x64.zip` → `external/llama.cpp-cpu`
- `llama-b13034-bin-win-cuda-13.5-x64.zip` **and** `cudart-llama-bin-win-cuda-13.5-x64.zip` → `external/llama.cpp-cuda`

Keep the two folders separate so the CPU build has no CUDA files.

### 6. Baseline models (instruction-tuned GGUF)

```powershell
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-fp16.gguf --local-dir models\qwen2.5-1.5b
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models\qwen2.5-1.5b
hf download bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-f16.gguf --local-dir models\llama3.2-1b
hf download bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf --local-dir models\llama3.2-1b
```

### 7. Benchmark data

```powershell
hf download ikawrakow/winogrande-eval-for-llama.cpp winogrande-debiased-eval.csv --repo-type dataset --local-dir data
hf download ikawrakow/validation-datasets-for-llama.cpp arc-easy-validation.bin --repo-type dataset --local-dir data
hf download ggml-org/ci wikitext-2-raw-v1.zip --repo-type dataset --local-dir data
Expand-Archive data\wikitext-2-raw-v1.zip -DestinationPath data
```

## Running the experiments

Before every speed run: laptop plugged in, Windows power mode set to **Best
performance**, other applications closed.

### Speed (CPU thread sweep, 128 tokens, 5 repetitions)

```powershell
# BitNet (bitnet.cpp)
.\external\BitNet\build\bin\Release\llama-bench.exe -m external\BitNet\models\BitNet-b1.58-2B-4T\ggml-model-i2_s.gguf `
  -p 0 -n 128 -t 1,2,3,4,6,8,12,16 -r 5 -o csv | Out-File -Encoding utf8 results\bitnet_threads.csv

# Baselines (current llama.cpp, CPU)
.\external\llama.cpp-cpu\llama-bench.exe `
  -m models\llama3.2-1b\Llama-3.2-1B-Instruct-f16.gguf `
  -m models\llama3.2-1b\Llama-3.2-1B-Instruct-Q4_K_M.gguf `
  -m models\qwen2.5-1.5b\qwen2.5-1.5b-instruct-fp16.gguf `
  -m models\qwen2.5-1.5b\qwen2.5-1.5b-instruct-q4_k_m.gguf `
  -p 0 -n 128 -t 1,2,3,4,6,8,12,16 -r 5 -o csv | Out-File -Encoding utf8 results\cpu_speed_baselines.csv

# Engine control: Llama on bitnet.cpp's older engine
.\external\BitNet\build\bin\Release\llama-bench.exe `
  -m models\llama3.2-1b\Llama-3.2-1B-Instruct-f16.gguf `
  -m models\llama3.2-1b\Llama-3.2-1B-Instruct-Q4_K_M.gguf `
  -p 0 -n 128 -t 1,2,3,4,6,8,12,16 -r 5 -o csv | Out-File -Encoding utf8 results\cpu_speed_llama_oldengine.csv

# GPU (all layers offloaded)
.\external\llama.cpp-cuda\llama-bench.exe `
  -m models\llama3.2-1b\Llama-3.2-1B-Instruct-f16.gguf `
  -m models\llama3.2-1b\Llama-3.2-1B-Instruct-Q4_K_M.gguf `
  -m models\qwen2.5-1.5b\qwen2.5-1.5b-instruct-fp16.gguf `
  -m models\qwen2.5-1.5b\qwen2.5-1.5b-instruct-q4_k_m.gguf `
  -ngl 99 -p 0 -n 128 -r 5 -o csv | Out-File -Encoding utf8 results\gpu_speed_baselines.csv
```

### Memory, accuracy, figures

```powershell
python scripts\measure_memory.py      # results\memory.csv (2048-token context)
python scripts\measure_accuracy.py    # results\accuracy.csv (WinoGrande, ARC-Easy, WikiText-2)
python scripts\make_figures.py        # figures\*.png/.pdf and results\summary.md
```

`measure_accuracy.py` also accepts `--bench {winogrande,arc,wikitext}` and
`--skip-bitnet` to rerun part of the evaluation; results are merged into the
existing CSV.

## Notes and limitations

- Results come from a single laptop; latency varied by a few percent between sessions.
- The report's memory figure counts only non-embedding weights at 1.58 bits; the
  figures here count all weights (BitNet stores ternary weights at 2 bits and keeps
  a 16-bit embedding table).
- 4-bit baselines use llama.cpp's Q4_K_M, not GPTQ/AWQ as in the report.
- ARC-Easy uses the 570-question validation split; llama.cpp's scoring differs from
  the lm-evaluation-harness used in the report.
- bitnet.cpp `404980e` prints a "missing pre-tokenizer type" warning for BitNet;
  BitNet vs. Llama perplexity is therefore approximate.
- Energy was not measured.

## References

- S. Ma et al., "BitNet b1.58 2B4T Technical Report," arXiv:2504.12285, 2025.
- J. Wang et al., "1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on CPUs," arXiv:2410.16144, 2024.
- [microsoft/BitNet](https://github.com/microsoft/BitNet) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).