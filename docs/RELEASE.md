# Anonymous source release

## Preserved

The original `dehallucination_sdpo/`, `scripts/`, `paper_figures/`, `tests/`, shell launchers, prompts, dependency declarations and unified inference entry point are copied unchanged. `source_snapshot.json` lists their relative paths and hashes. New documentation describes a portable invocation of these entry points, not a new algorithm.

The framework PNG is rendered from the current manuscript framework, using the same top crop as the manuscript. It is a static image, with no PDF author fields, editable-slide metadata, or external image host.

## Not included

- Interaction datasets, item catalogs, materialized artifacts, model weights and adapters.
- Private training/evaluation logs, generated predictions, calibration budgets or benchmark-result files.
- Manuscript drafts, private reference PDFs, editable Keynote files and earlier figure variants.
- Server-specific notes, personal absolute paths, old resume snapshots, duplicate ZIP files, virtual environments, credentials, `.git` history or macOS metadata files.

The release is intended for fresh, manifest-bound experiments. Historical resume compatibility is not established merely by extracting this package next to an older checkpoint.

## Verification boundaries

The release passed **214 CPU tests**, Python/shell syntax checks, and the documented CLI checks; see [verification.json](verification.json) for the environment and coverage. These checks are not an end-to-end CUDA training run. No benchmark number is created or inferred by this packaging process.

## Third-party resources and licensing

Pretrained models, datasets, dependencies and externally fetched baseline implementations retain their respective terms. Their use is not licensed by this package. No blanket open-source license has been selected for the project in this release; public source visibility alone does not grant an unrestricted redistribution license. The project owner should select the applicable license before general redistribution and retain any required third-party notices.

## Before publishing

Review the repository account, commit author, remote URL, linked assets and any files added after packaging for identifying information. Create a new anonymous repository without importing private commit history. Publish the **contents of the release folder**, not this folder's parent experiment directory.
