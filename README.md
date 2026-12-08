# Muon variants × architectures

Course project for Berkeley CS 282. We compare six optimizers — AdamW, Muon, Moonlight-Muon,
Manifold Muon, MuonAll and Lion-Muon — under one equal-tuning protocol, on MLPs of width 128/256/512
(CIFAR-5m) and on tiny Qwen3-style transformers, dense and MoE (FineWeb-Edu).

**Status:** the MLP, dense-transformer and small MoE studies are complete. The MoE study ran on
Kaggle T4 GPUs. Its saved fp32 CUDA results contain three completed fresh seeds (1–3) for each
of the six optimizers at the 1× budget (2,441 steps, about 20M training tokens). Mean final
validation loss was 3.8860 for AdamW, 3.7609 for Muon, 3.7530 for Moonlight, 3.8084 for MuonAll,
3.7782 for Lion-Muon and 3.9808 for Manifold Muon. See the rebuilt MoE section of
`tables/main.md` for seed spread and speedups.

## Where things are

| Path | What |
|---|---|
| `PLAN.md` | The plan and its Decisions log. This is the source of truth. |
| `DEVIATIONS.md` | Every departure from the plan, with the reason. |
| `PROGRESS.md` | Running log of what was done and when. |
| `docs/team_briefing.pdf` | Short briefing: what we do, why, and what changed from the proposal. |
| `docs/manifold_audit.md` | Why Manifold Muon lags, and the checks that rule out a bug. |
| `docs/figures_spec.md` | Specification of the report's figures. |
| `paper/method.tex`, `paper/method.pdf` | Method section in NeurIPS format (two pages). Build: `cd paper && latexmk -pdf main.tex`. |
| `figures/` | The generated figures (PNG and PDF). |
| `tables/main.md`, `tables/hypotheses.csv` | Main results table and hypothesis verdicts. |
| `results/<study>/*.json` | One file per run: config, final losses, FLOPs. |
| `logs/<study>/*.jsonl` | One file per run: the training curve and diagnostics. |
| `muonarch/` | Code: optimizers, models, training loop, study definitions, analysis, figures. |
| `configs/` | One YAML per study. |
| `third_party/manifolds/`, `third_party/lion_muon/` | Reference code for Manifold Muon and Lion-Muon, vendored unmodified (test oracles). |

## Setup

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -q          # about 4 minutes
```

## Rebuild the figures and tables (no training, no datasets needed)

The results and logs are in the repo, so this works on a fresh clone:

```
uv run python -m muonarch.figures    # writes figures/*.png and *.pdf
uv run python -m muonarch.tables     # writes tables/main.md and tables/hypotheses.csv
```

Both commands read the JSON files under `results/`, including
`results/{mlp128,mlp256,mlp512,dense,moe}/*.json`. The main results table uses these files for
the reported statistics, including the MoE values for Table 3. Both commands also load
`logs/<study>/*.jsonl` for curve and diagnostic plots or hypothesis verdicts. The figures command
additionally reads `logs/diagnostics/manifold_audit/summary.jsonl` for the manifold audit panel
when that file is present. `figures/moe_figures.{png,pdf}` uses fresh-run result JSONs for dense
and MoE final validation loss, plus MoE eval logs for expert-share entropy.

The hardware planning table uses a separate timing input. With the original
`hardware-results.csv`, rebuild it with `uv run python scripts/timing.py --csv hardware-results.csv`.

## Datasets

The datasets are not in git. Put them under `data/`. The code checks a content hash and refuses
to run on data that differs from ours.

**CIFAR-5m (MLP studies, 5.2 GB).** Downloaded from Google's public storage and split
deterministically:

```
uv run python scripts/prepare_cifar5m.py --out data/cifar5m
```

**FineWeb-Edu tokens (transformer studies, 94 MB).** Download our exact copy from Hugging Face
(public, no login needed):
<https://huggingface.co/datasets/Paulopasso/fineweb-edu-bpe4096-45m>

```
uv run hf download Paulopasso/fineweb-edu-bpe4096-45m --repo-type dataset --local-dir data/fineweb
```

It holds `train.bin` (45,045,743 tokens), `val.bin` (2,000,000 tokens), `tokenizer.json`
(4,096-token byte-level BPE) and `meta.json`; version `fineweb-edu-10bt-v1-5d037df91d97`.

`scripts/prepare_fineweb.py` can rebuild it from the raw text, but a different library version
can change the tokens, and the code would then refuse to run. Use the download.

## Laptop demo (CIFAR-10)

```sh
uv run python scripts/demo_cifar10.py --device cpu
```

This downloads official CIFAR-10 (about 170 MB) on first use. It uses 45,000 training images,
5,000 validation images, and the official 10,000-image test split. The width-128 AdamW demo
trains for 351 steps, then reports validation and test metrics through the standard trainer.
The dataset, result JSON and training log are kept under `data/cifar10-demo/`. Pass
`--device mps` on an Apple Silicon machine with MPS available.

## Run MoE on a Kaggle T4

1. Create a Kaggle notebook, select the T4 GPU accelerator, and enable Internet for dependency
   and dataset downloads. If the GitHub clone needs authentication, attach the branch ZIP to
   the notebook and extract it in `/kaggle/working`. Run the remaining commands from the
   extracted repository directory.
2. In a Bash cell, clone the branch (if using Git), install the locked environment, and verify
   that PyTorch sees the T4. The runner uses one GPU per process.

   ```bash
   cd /kaggle/working
   git clone --branch moe-kaggle https://github.com/bfliao/muon-variants-282.git
   cd muon-variants-282
   python -m pip install uv
   uv sync --locked
   nvidia-smi
   uv run python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
   ```
3. Download the pinned FineWeb-Edu tokens into the repository:

   ```bash
   uv run hf download Paulopasso/fineweb-edu-bpe4096-45m --repo-type dataset --local-dir data/fineweb
   ```
4. To rerun the 18 headline jobs with their saved settings, replay the completed fresh-seed
   configs into a separate run directory. Use the same repository working directory in every
   cell. The saved records report CUDA and fp32. Exact bitwise reproduction across software
   versions is hardware- and environment-dependent.

   ```bash
   uv run python - <<'PY'
   import json
   from pathlib import Path
   from muonarch import train

   repo = Path.cwd()
   output = repo / "data" / "kaggle-moe-replay"
   for path in sorted((repo / "results" / "moe").glob("*.json")):
       result = json.loads(path.read_text(encoding="utf-8"))
       config = result["config"]
       if config["phase"] == "fresh_seed" and result["status"] == "completed":
           config["data_path"] = str(repo / "data" / "fineweb")
           replay = train.run(config, output, device="cuda:0")
           if replay["status"] != "completed":
               raise RuntimeError(f"{path.name}: {replay['status']}")
   PY
   ```

   For the full tuning DAG, keep the dense donor results and use a separate output root.
   Run this from a clean branch checkout with the pinned dataset already downloaded:

   ```bash
   run_root=/kaggle/working/moe-full
   mkdir -p "$run_root/results" "$run_root/data"
   cp -r results/dense "$run_root/results/"
   ln -sfn "$PWD/data/fineweb" "$run_root/data/fineweb"
   uv run python -m muonarch.runner --study moe --root "$run_root" --device cuda:0 --status
   uv run python -m muonarch.runner --study moe --root "$run_root" --device cuda:0
   ```
5. Save the run directory as notebook output before the session ends. Restore it to resume
   from completed runs, including any checkpoints needed for the full tuning DAG.

## Running a study

Runs are resumable and keyed by a hash of their config; finished runs are never repeated.

```
uv run python -m muonarch.runner --study mlp128 --status     # what is done, what is pending
uv run python -m muonarch.runner --study mlp128 --dry-run    # list the jobs that would run
caffeinate -i uv run python -m muonarch.runner --study mlp128
```

Each MLP process loads CIFAR-5m into memory (about 10 GB), so run one MLP study at a time on a
laptop. Runs use fp32 on Apple-silicon GPUs. Talk to Paul before launching anything long: only
one person launches the long runs, so the protocol stays identical across runs.
