# DeHall-SDPO

### Preference Optimization Is Not Enough: Harnessing Catalog Support for Generative Recommendation

Anonymous research code for **DeHall-SDPO**, a dehallucination-oriented extension of Softmax-DPO for candidate-conditioned, text-generating recommendation.

![DeHall-SDPO framework: preference learning, sequence- and prefix-level support control, and unmasked evaluation](assets/framework.png)

**Learn preferences and preserve valid-generation support.** Relative preference objectives can improve chosen-versus-rejected margins without preserving the probability of valid item sequences. DeHall-SDPO combines the S-DPO objective with:

1. **Full-slate preference ranking (LPR):** rank the chosen item against every real displayed candidate using raw, EOS-inclusive policy log probabilities.
2. **Dual slate-mass control:** regulate the total probability of complete slate-item sequences with an SFT-calibrated budget and an adaptive multiplier.
3. **On-policy prefix support:** penalize catalog-invalid continuation mass at valid prefixes visited by the current policy.

The policy is updated during training; free-generation evaluation does **not** apply a catalog token mask. Slate mass and catalog mass are distinct: a catalog-valid item can lie outside the displayed slate.

See [the method-to-code map](docs/METHOD.md) for the objectives and their implementation entry points.

## Contents

- [Installation](#installation)
- [Data and model preparation](#data-and-model-preparation)
- [Training and evaluation](#training-and-evaluation)
- [Metrics and interpretation](#metrics-and-interpretation)
- [Repository map](#repository-map)
- [Reproducibility and release scope](#reproducibility-and-release-scope)

## Installation

Use Python 3.10 or newer and a CUDA-capable PyTorch environment for 4-bit training. Install a PyTorch build appropriate for your GPU before installing the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Run commands from the repository root. Training and model-based evaluation require external model weights and data; the unit tests use synthetic fixtures. `requirements.txt` records supported version ranges, not an exact lockfile for every historical experiment. Preserve the runtime versions recorded in a run when reproducing that run.

## Data and model preparation

The main experimental backbone is **Mistral-7B-Instruct-v0.3**. Supply a local pretrained-model directory including its tokenizer. This source release contains neither pretrained weights, trained adapters, nor recommendation interaction data.

The legacy data interface supports **MovieLens, Yelp, Amazon Book, Amazon Movie, and Amazon CD**. It freezes prompts, candidate order, preference-negative pools, splits, and a catalog into a shared artifact used by SFT, DPO, S-DPO, and DeHall-SDPO.

See [data layout and schemas](docs/DATA.md) before running the [complete command guide](docs/COMMANDS.md). Existing frozen artifacts can be reused without re-materializing them.

> The default catalog is the union of observed titles across the frozen splits. Results using it are **observed-union diagnostics**, not an independently verified ex-ante catalog experiment. The code records this distinction. An external catalog requires an explicit provenance declaration.

## Training and evaluation

Follow [docs/COMMANDS.md](docs/COMMANDS.md) in order:

1. Materialize and validate one dataset.
2. Train completion-only SFT.
3. Train DPO with **K=1** and S-DPO with **K=3** from the same SFT adapter.
4. Score the SFT validation slate and calibrate its mass budget.
5. Train DeHall-SDPO or a component ablation through `commands/20_train_v2.sh`.
6. Evaluate candidate ranking and unmasked generation through `inference.py`.

The guide provides explicit paths and parameters; it does not rely on the legacy wrappers' original parent-directory layout. The original wrappers remain available for compatibility. The separate v2 implementation retains the original SFT/DPO/S-DPO code path.

| Training path | Preference comparison | Additional signals |
| --- | --- | --- |
| SFT | Chosen response only | Completion-only likelihood |
| DPO | One frozen negative | None |
| S-DPO | Three frozen negatives | None |
| DeHall-SDPO v2 | Three frozen negatives | Full-slate LPR, dual mass, on-policy prefix |

The preference-negative count is **not** the slate size. In particular, an artifact with a three-item negative pool still retains its full 19/20-item candidate slate for v2 ranking and mass control. Capacity-padding slots are excluded from every objective and metric.

## Metrics and interpretation

- **Policy ranking:** total conditional sequence log probability including EOS, without length normalization. Report HR@1/3/5/10, NDCG@1/3/5/10 and MRR; Accuracy and HR@1 coincide for one target.
- **Generation:** exact catalog-string membership and target hits, after surrounding-whitespace stripping. Distinguish catalog-invalid outputs, catalog-valid outputs outside the slate, and incorrect but valid recommendations.
- **Support:** full-slate mass, reference-relative reward diagnostics, and first-exit/prefix-support statistics. Ranking scores alone do not measure free-generation validity.
- **Uncertainty:** evaluation exports per-example records and bootstrap intervals. A single training seed does not establish across-seed robustness.

`--tasks all` runs **ranking + greedy + nucleus sample-10 + free beam-10**. It does **not** include the expensive sample-100 diagnostic. The latter must be requested explicitly with `--tasks sample100 --temperature 1 --top_p 1 --top_k 0`; only full-policy ancestral sampling supports a direct comparison between sequence-event mass and empirical outside-slate probability. Canonical token-event membership and strict decoded-string membership must not be conflated.

The [command guide](docs/COMMANDS.md) includes checkpoint evaluation and plotting entry points. Training writes `run_config.json`, `training_log.jsonl`, and exported training histories; evaluation writes metrics, per-example outputs, and provenance records.

## Repository map

```text
dehallucination_sdpo/   Losses, trainers, data, tokenization, tries, scoring
scripts/               SFT, preference training, calibration, evaluation, plots
commands/              Original experiment launchers and component arms
inference.py           Unified ranking and free-generation evaluation
paper_figures/         Evidence validation and scientific plotting
prompts/               Dataset-specific prompt templates
tests/                 Synthetic numerical, protocol and regression tests
assets/framework.png   Current main framework figure
docs/                  Portable commands, data protocol and release notes
```

## Reproducibility and release scope

This is a **source-code release**, not a bundle of trained checkpoints or finished benchmark results. The method, evaluation, plotting, prompt, and original test files were copied byte-for-byte; [the source snapshot](docs/source_snapshot.json) records their SHA-256 hashes. Packaging adds documentation and the framework image without changing the losses or trainers.

Do not edit implementation files during a training process. Checkpoints and manifests bind code, data, initialization, and runtime settings; an old checkpoint must not be silently resumed under a different implementation. Do not overwrite provenance to make a failed check pass.

Validation is used for calibration and hyperparameter selection. Evaluate the selected configuration on a common held-out split for final comparisons; do not pool validation and test results. Exact historical replication also requires the original frozen inputs, seed, batch/accumulation settings, selection rule, and environment.

See [release notes](docs/RELEASE.md) for verification coverage and redistribution boundaries. No author identity, institutional affiliation, experiment logs, model weights, or repository history is intentionally included in this anonymous package.
