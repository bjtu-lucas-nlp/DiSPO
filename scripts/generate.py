#!/usr/bin/env python3
"""Generate auditable free or trie-constrained recommendation beams."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import transformers
from torch.nn.utils.rnn import pad_sequence
from transformers import set_seed

from dehallucination_sdpo.data import (
    adapter_run_config_provenance,
    base_model_provenance,
    catalog_scope_from_manifest,
    load_catalog,
    peft_adapter_provenance,
    read_records,
    sha256_file,
    sha256_json,
    validate_artifact_manifest,
    validate_training_artifact_manifest,
)
from dehallucination_sdpo.evaluation import infer_generation_protocol, trim_with_eos
from dehallucination_sdpo.losses import log_allowed_mass
from dehallucination_sdpo.models import load_inference_model, load_tokenizer
from dehallucination_sdpo.trie import build_catalog_trie


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--adapter_path", default="", help="Empty evaluates the base model")
    parser.add_argument(
        "--policy_run_config",
        default="",
        help="Explicit truthful run_config path for a manifest-bound legacy adapter.",
    )
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--decode_mode", choices=["free", "constrained", "sample"], default="free")
    parser.add_argument("--num_beams", type=int, default=10)
    parser.add_argument("--num_return_sequences", type=int, default=10)
    parser.add_argument(
        "--generation_return_batch_size",
        type=int,
        default=0,
        help=(
            "For sampling only, generate this many returned trajectories per model.generate "
            "call while preserving one auditable output row. 0 generates all returns at once."
        ),
    )
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_prompt_length", type=int, default=1536)
    parser.add_argument(
        "--diagnostic_micro_batch_size",
        type=int,
        default=1,
        help="Continuation trajectories per support-diagnostic forward pass.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help=(
            "Sampling top-k cutoff. Use 0 with top_p=1 for untruncated ancestral "
            "sampling. Omission preserves the checkpoint generation_config for "
            "backward compatibility with completed experiments."
        ),
    )
    parser.add_argument(
        "--ancestral_sampling",
        action="store_true",
        help=(
            "Explicitly neutralize common generation-time logits filters. Requires "
            "sample mode, temperature=1, top_p=1, and top_k=0."
        ),
    )
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--allow_smoke_subset",
        action="store_true",
        help="Permit max_samples>0 for debugging; output is marked paper-ineligible.",
    )
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _resolved_local_or_identifier(raw: str) -> str:
    if not raw:
        return ""
    path = Path(raw).expanduser()
    return str(path.resolve()) if path.exists() else raw


def validate_policy_training_binding(
    model_name: str,
    artifact_dir: Path,
    artifact_hashes: Dict[str, str],
    split: str,
    max_prompt_length: int,
    adapter_provenance: Dict[str, Any] | None,
    training_provenance: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Verify that generation uses the exact bound model and training artifact."""

    evaluated_model = base_model_provenance(model_name)
    if not evaluated_model.get("identity_sha256"):
        raise ValueError(
            "Formal schema-v3 evaluation requires a locally hashed base-model identity"
        )
    if evaluated_model.get("weight_content_hashed") is not True:
        raise ValueError(
            "Formal schema-v3 evaluation requires SHA-256 hashes of base-model weights"
        )
    trained_artifact = Path(
        str(training_provenance.get("artifact_dir", ""))
    ).expanduser().resolve()
    artifact_path_matches = trained_artifact == artifact_dir
    if training_provenance.get("artifact_manifest_sha256") != artifact_hashes["manifest"]:
        raise ValueError(
            "Generation artifact manifest hash differs from the training binding"
        )
    training_config = training_provenance.get("training_config")
    bound_prompt_length = (
        training_config.get("max_prompt_length")
        if isinstance(training_config, dict)
        else None
    )
    if bound_prompt_length is None or int(bound_prompt_length) != max_prompt_length:
        raise ValueError(
            "Generation max_prompt_length must equal the manifest-bound training "
            f"budget: training={bound_prompt_length}, "
            f"generation={max_prompt_length}"
        )
    bound_artifact_hashes = training_provenance.get("artifact_content_sha256")
    if not isinstance(bound_artifact_hashes, dict):
        raise ValueError("Training binding is missing actual artifact content hashes")
    _, current_artifact_hashes = validate_training_artifact_manifest(artifact_dir)
    if bound_artifact_hashes != current_artifact_hashes:
        raise ValueError(
            "Frozen train/validation/test/catalog content changed since policy binding"
        )
    if (
        bound_artifact_hashes.get(split) != artifact_hashes["split"]
        or bound_artifact_hashes.get("catalog") != artifact_hashes["catalog"]
    ):
        raise ValueError(
            "Generation split/catalog content differs from the training-time binding"
        )
    trained_model = training_provenance.get("base_model_provenance")
    if not isinstance(trained_model, dict) or (
        trained_model.get("identity_sha256") != evaluated_model.get("identity_sha256")
    ):
        raise ValueError(
            "Generation base model differs from the manifest-bound training base model"
        )
    adapter_base = str(
        (adapter_provenance or {}).get("base_model_name_or_path") or ""
    ).strip()
    if not adapter_base:
        raise ValueError("adapter_config.json is missing base_model_name_or_path")
    declared_path = Path(adapter_base).expanduser()
    declaration_resolvable = declared_path.exists()
    declaration_matches = False
    if declaration_resolvable:
        declared_base_provenance = base_model_provenance(adapter_base)
        declaration_matches = (
            declared_base_provenance.get("identity_sha256")
            == evaluated_model.get("identity_sha256")
        )
        if not declaration_matches:
            raise ValueError(
                "adapter_config base_model_name_or_path resolves to different base weights"
            )
    declaration_status = (
        "directly_verified"
        if declaration_matches
        else "legacy_unresolvable_declaration_manifest_content_binding_used"
    )
    return (
        {
            "artifact_path_verified": artifact_path_matches,
            "artifact_content_identity_verified": True,
            "artifact_relocation_status": (
                "original_training_path"
                if artifact_path_matches
                else "relocated_content_identical_artifact"
            ),
            "artifact_manifest_hash_verified": True,
            "artifact_content_hashes_verified": True,
            "all_training_artifact_content_hashes_verified": True,
            "base_model_identity_verified": True,
            "base_model_weight_content_verified": True,
            "adapter_base_model_binding_verified": True,
            "prompt_token_budget_verified": True,
            "adapter_declared_base_model_verified": declaration_matches,
            "adapter_base_model_declaration_status": declaration_status,
        },
        evaluated_model,
    )


@torch.no_grad()
def trajectory_scores(
    model,
    prompt_ids: List[int],
    continuations: Sequence[Sequence[int]],
    trie,
    tokenizer,
    micro_batch_size: int = 1,
):
    """Score trie support without materializing beam10 [B,L,V] logits at once."""

    if micro_batch_size <= 0:
        raise ValueError("diagnostic_micro_batch_size must be positive")
    device = next(model.parameters()).device
    output = []
    for start in range(0, len(continuations), micro_batch_size):
        packed, metadata = [], []
        for continuation in continuations[start:start + micro_batch_size]:
            trace = trie.trace(continuation, tokenizer.eos_token_id)
            states = list(trace.states)
            if not states:
                packed.append(prompt_ids)
                metadata.append((trace, [], []))
                continue
            max_position = max(state.position for state in states)
            packed.append(prompt_ids + list(continuation[:max_position]))
            positions = [len(prompt_ids) - 1 + state.position for state in states]
            allowed = [state.allowed_token_ids for state in states]
            metadata.append((trace, positions, allowed))
        tensors = [
            torch.tensor(ids, dtype=torch.long, device=device) for ids in packed
        ]
        input_ids = pad_sequence(
            tensors, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        # PAD may equal EOS.  All real sequence tokens are a contiguous prefix,
        # so construct attention from lengths instead of token identity.
        attention = torch.zeros_like(input_ids)
        for row, ids in enumerate(packed):
            attention[row, :len(ids)] = 1
        raw_logits = model(
            input_ids=input_ids,
            attention_mask=attention,
            use_cache=False,
        ).logits
        for row, (trace, positions, allowed) in enumerate(metadata):
            if not positions:
                masses = []
                surrogate = 0.0
            else:
                selected = torch.stack(
                    [raw_logits[row, position].float() for position in positions]
                )
                log_mass = log_allowed_mass(selected, allowed)
                masses = log_mass.exp().cpu().tolist()
                surrogate = float((-log_mass).sum().item())
            output.append(
                {
                    "exited": trace.exited,
                    "exit_position": trace.exit_position,
                    "completed_item_tokens": trace.completed_item,
                    "support_mass_mean": (
                        sum(masses) / len(masses) if masses else 0.0
                    ),
                    "support_hazard_max": max(
                        (1.0 - value for value in masses), default=1.0
                    ),
                    "support_hazard_mean": (
                        sum(1.0 - value for value in masses) / len(masses)
                        if masses
                        else 1.0
                    ),
                    "trajectory_support_loss": surrogate,
                    "prefix_support_masses": masses,
                }
            )
        del raw_logits, input_ids, attention
    return output


def main() -> None:
    args = parse_args()
    if args.num_beams <= 0 or args.num_return_sequences <= 0:
        raise ValueError("num_beams and num_return_sequences must be positive")
    if args.generation_return_batch_size < 0:
        raise ValueError("generation_return_batch_size must be non-negative")
    if args.generation_return_batch_size > 0 and args.decode_mode != "sample":
        raise ValueError("generation_return_batch_size is supported only for sampling")
    if (
        args.max_new_tokens <= 0
        or args.max_prompt_length <= 0
        or args.diagnostic_micro_batch_size <= 0
    ):
        raise ValueError("generation token budgets must be positive")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be positive and top_p must be in (0, 1]")
    if args.top_k is not None and args.top_k < 0:
        raise ValueError("top_k must be non-negative when specified")
    if args.ancestral_sampling and not (
        args.decode_mode == "sample"
        and args.num_beams == 1
        and args.temperature == 1.0
        and args.top_p == 1.0
        and args.top_k == 0
    ):
        raise ValueError(
            "--ancestral_sampling requires --decode_mode sample --num_beams 1 "
            "--temperature 1.0 --top_p 1.0 --top_k 0"
        )
    if args.max_samples < 0:
        raise ValueError("max_samples must be non-negative; 0 means all")
    if args.max_samples > 0 and not args.allow_smoke_subset:
        raise ValueError(
            "max_samples>0 is smoke-only; pass --allow_smoke_subset explicitly. "
            "Such output is rejected by the paper builder."
        )
    if args.decode_mode == "sample" and args.num_beams != 1:
        raise ValueError("Sampling requires --num_beams 1")
    if args.num_return_sequences > args.num_beams and args.decode_mode != "sample":
        raise ValueError("num_return_sequences cannot exceed num_beams for beam decoding")
    artifact_dir = Path(args.artifact_dir).expanduser().resolve()
    for name in (f"{args.split}.jsonl", "catalog.json", "manifest.json"):
        if not (artifact_dir / name).is_file():
            raise FileNotFoundError(artifact_dir / name)
    if args.adapter_path:
        raw_adapter = Path(args.adapter_path).expanduser()
        if (raw_adapter.is_absolute() or args.adapter_path.startswith(".")) and not raw_adapter.resolve().is_dir():
            raise FileNotFoundError(f"adapter_path: {raw_adapter.resolve()}")
    set_seed(args.seed)
    all_rows = read_records(artifact_dir / f"{args.split}.jsonl")
    manifest, initial_hashes = validate_artifact_manifest(
        artifact_dir, args.split, full_split_count=len(all_rows)
    )
    _, initial_training_artifact_hashes = validate_training_artifact_manifest(
        artifact_dir
    )
    rows = all_rows
    if args.max_samples > 0:
        rows = rows[:args.max_samples]
    if not rows:
        raise ValueError("No generation examples")
    catalog = load_catalog(artifact_dir / "catalog.json")
    if manifest.get("catalog_size") is None or int(manifest["catalog_size"]) != len(catalog):
        raise ValueError(
            "Frozen artifact catalog_size mismatch: "
            f"manifest={manifest.get('catalog_size')}, actual={len(catalog)}"
        )
    catalog_set = set(catalog)
    ids = [str(row.get("id", "")).strip() for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Generation split IDs are empty or duplicated")
    evaluated_ids_sha256 = sha256_json(ids)
    formal_evaluation_eligible = args.max_samples == 0
    for row in rows:
        candidates = [str(value) for value in row.get("candidates", [])]
        chosen = str(row.get("chosen", ""))
        if not str(row.get("prompt", "")):
            raise ValueError(f"{row.get('id')}: prompt is empty")
        if not candidates or len(candidates) != len(set(candidates)):
            raise ValueError(f"{row.get('id')}: candidate slate is empty or duplicated")
        if candidates.count(chosen) != 1:
            raise ValueError(
                f"{row.get('id')}: chosen must occur exactly once in candidates"
            )
    missing_titles = sorted(
        {
            str(title)
            for row in rows
            for title in row.get("candidates", [])
            if str(title) not in catalog_set
        }
    )
    if missing_titles:
        raise ValueError(
            f"Generation split has candidate titles absent from catalog: {missing_titles[:3]}"
        )
    tokenizer = load_tokenizer(args.model_name)
    if tokenizer.eos_token_id is None:
        raise ValueError("Auditable generation requires tokenizer.eos_token_id")
    tokenizer.padding_side = "left"
    # Match the SFT/preference collators: retain the candidate slate and answer
    # cue at the right edge of an overlong prompt.
    tokenizer.truncation_side = "left"
    trie = build_catalog_trie(catalog, tokenizer, include_leading_space_variant=True)
    output_path = Path(args.output_jsonl).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = output_path.with_suffix(output_path.suffix + ".config.json")
    protocol_config = {
        "decode_mode": args.decode_mode,
        "num_beams": args.num_beams,
        "num_return_sequences": args.num_return_sequences,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "ancestral_sampling": args.ancestral_sampling,
    }
    decode_protocol = infer_generation_protocol(protocol_config)
    initial_adapter_provenance = peft_adapter_provenance(
        args.adapter_path, "generation_policy_adapter"
    )
    initial_training_provenance = adapter_run_config_provenance(
        args.adapter_path,
        "generation_policy_training_run",
        args.policy_run_config,
    )
    if args.adapter_path and (
        initial_training_provenance.get("found") is not True
        or initial_training_provenance.get("training_seed") is None
        or initial_training_provenance.get("checkpoint_binding_verified") is not True
        or not initial_training_provenance.get(
            "experimental_training_signature_sha256"
        )
        or initial_training_provenance.get(
            "missing_required_training_config_fields"
        ) not in ([], ())
        or initial_training_provenance.get("binding_strength") not in {
            "training_time_atomic",
            "posthoc_existing_run_config",
            "user_attested_posthoc",
        }
    ):
        raise ValueError(
            "Schema-v3 evaluation requires a policy_manifest.json that binds the "
            "adapter hash to its run_config and true training seed. Run "
            "scripts.bind_policy_manifest once for an existing checkpoint."
        )
    initial_base_model_provenance = base_model_provenance(args.model_name)
    policy_training_compatibility = None
    if args.adapter_path:
        policy_training_compatibility, validated_base_model = (
            validate_policy_training_binding(
                args.model_name,
                artifact_dir,
                initial_hashes,
                args.split,
                args.max_prompt_length,
                initial_adapter_provenance,
                initial_training_provenance,
            )
        )
        if validated_base_model != initial_base_model_provenance:
            raise AssertionError("Inconsistent base-model provenance computation")
    config_path.write_text(
        json.dumps(
            {
                **vars(args),
                "metric_schema_version": 3,
                "decode_protocol": decode_protocol,
                "policy_adapter_provenance": initial_adapter_provenance,
                "policy_training_run_provenance": initial_training_provenance,
                "policy_training_compatibility": policy_training_compatibility,
                "base_model_provenance": initial_base_model_provenance,
                "training_seed": initial_training_provenance.get("training_seed"),
                "experimental_training_signature_sha256": initial_training_provenance.get(
                    "experimental_training_signature_sha256"
                ),
                "binding_strength": initial_training_provenance.get("binding_strength"),
                "training_family": initial_training_provenance.get("training_family"),
                "training_neg_num": (
                    initial_training_provenance.get("training_config", {}).get(
                        "neg_num", "not_applicable"
                    )
                ),
                "sft_initialization_adapter_sha256": initial_training_provenance.get(
                    "sft_initialization_adapter_sha256"
                ),
                "sft_initialization_training_seed": initial_training_provenance.get(
                    "sft_initialization_training_seed"
                ),
                "training_artifact_content_sha256": initial_training_provenance.get(
                    "training_artifact_content_sha256"
                ),
                "training_control_signature_sha256": initial_training_provenance.get(
                    "training_control_signature_sha256"
                ),
                "evaluated_ids_sha256": evaluated_ids_sha256,
                "n_full_split_examples": len(all_rows),
                "n_evaluated_examples": len(rows),
                "formal_evaluation_eligible": formal_evaluation_eligible,
                "policy_adapter_sha256": (
                    (initial_adapter_provenance or {}).get("content_sha256")
                ),
                "completed": False,
                "status": "generation_in_progress",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    model = load_inference_model(args.model_name, args.adapter_path, args.load_in_4bit)
    with output_path.open("w", encoding="utf-8") as handle:
        for row_index, row in enumerate(rows):
            encoded = tokenizer(
                row["prompt"],
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_prompt_length,
            ).to(next(model.parameters()).device)
            prompt_width = encoded.input_ids.shape[1]
            prompt_ids = encoded.input_ids[0].tolist()
            generation_kwargs: Dict[str, Any] = dict(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                # Beam search needs step scores to expose sequences_scores.
                # Greedy/sample do not; retaining [steps, returns, vocab]
                # would waste substantial GPU memory.
                output_scores=bool(args.decode_mode != "sample" and args.num_beams > 1),
            )
            if args.decode_mode == "sample":
                generation_kwargs.update(
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=1,
                    num_return_sequences=args.num_return_sequences,
                )
                if args.top_k is not None:
                    generation_kwargs["top_k"] = args.top_k
                if args.ancestral_sampling:
                    # Draw from the policy softmax itself, rather than a model-
                    # checkpoint sampling preset. These are the non-neutral
                    # logits processors/warpers commonly carried by
                    # GenerationConfig in the supported Transformers versions.
                    generation_kwargs.update(
                        typical_p=1.0,
                        min_p=None,
                        epsilon_cutoff=0.0,
                        eta_cutoff=0.0,
                        repetition_penalty=1.0,
                        encoder_repetition_penalty=1.0,
                        no_repeat_ngram_size=0,
                        encoder_no_repeat_ngram_size=0,
                        bad_words_ids=None,
                        sequence_bias=None,
                        diversity_penalty=0.0,
                        suppress_tokens=None,
                        begin_suppress_tokens=None,
                        forced_bos_token_id=None,
                        forced_eos_token_id=None,
                    )
            else:
                generation_kwargs.update(
                    do_sample=False,
                    num_beams=args.num_beams,
                    num_return_sequences=args.num_return_sequences,
                    early_stopping=True,
                )
            if args.decode_mode == "constrained":
                def allowed_tokens_fn(batch_id, sequence_ids):
                    del batch_id
                    generated_prefix = sequence_ids[prompt_width:].tolist()
                    allowed = trie.allowed_next(generated_prefix, tokenizer.eos_token_id)
                    return list(allowed) if allowed else [int(tokenizer.eos_token_id)]
                generation_kwargs["prefix_allowed_tokens_fn"] = allowed_tokens_fn
            set_seed(args.seed + row_index)
            return_batch_size = (
                args.generation_return_batch_size or args.num_return_sequences
            )
            continuation_ids: List[List[int]] = []
            sequence_score_values: List[float | None] = []
            for return_offset in range(0, args.num_return_sequences, return_batch_size):
                current_returns = min(
                    return_batch_size, args.num_return_sequences - return_offset
                )
                chunk_kwargs = dict(generation_kwargs)
                chunk_kwargs["num_return_sequences"] = current_returns
                generated = model.generate(**chunk_kwargs)
                if generated.sequences.shape[0] != current_returns:
                    raise RuntimeError(
                        f"{row['id']}: expected {current_returns} generated sequences "
                        f"in return batch, got {generated.sequences.shape[0]}"
                    )
                chunk_ids = [
                    trim_with_eos(sequence[prompt_width:].tolist(), tokenizer)
                    for sequence in generated.sequences
                ]
                continuation_ids.extend(chunk_ids)
                sequence_scores = getattr(generated, "sequences_scores", None)
                sequence_score_values.extend(
                    [float(value.item()) for value in sequence_scores]
                    if sequence_scores is not None
                    else [None] * len(chunk_ids)
                )
                del generated, sequence_scores
            if len(continuation_ids) != args.num_return_sequences:
                raise AssertionError("Sampling return batching lost generated trajectories")
            diagnostics = trajectory_scores(
                model,
                prompt_ids,
                continuation_ids,
                trie,
                tokenizer,
                args.diagnostic_micro_batch_size,
            )
            beams = []
            for rank, (ids, diagnostic, sequence_score) in enumerate(
                zip(continuation_ids, diagnostics, sequence_score_values), 1
            ):
                terminated_with_eos = bool(
                    tokenizer.eos_token_id is not None
                    and ids
                    and ids[-1] == int(tokenizer.eos_token_id)
                )
                entry = {
                    "text": tokenizer.decode(ids, skip_special_tokens=True),
                    "token_ids_with_eos": ids,
                    "terminated_with_eos": terminated_with_eos,
                    "reached_max_new_tokens": bool(
                        not terminated_with_eos and len(ids) >= args.max_new_tokens
                    ),
                    "sequence_score": sequence_score,
                    **diagnostic,
                }
                if args.decode_mode == "sample":
                    entry["sample_index"] = rank
                else:
                    entry["rank"] = rank
                beams.append(entry)
            result = {
                "id": row["id"],
                "user_id": str(row.get("user_id", "")).strip() or str(row["id"]),
                "ground_truth": row["chosen"],
                "candidates": row["candidates"],
                "decode_mode": args.decode_mode,
                "decode_protocol": decode_protocol,
                "seed": args.seed + row_index,
                "beams": beams,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if (row_index + 1) % 100 == 0:
                print(f"generated {row_index + 1}/{len(rows)}")
    _, final_hashes = validate_artifact_manifest(
        artifact_dir, args.split, full_split_count=len(all_rows)
    )
    if final_hashes != initial_hashes:
        raise RuntimeError(
            "Frozen artifact files changed during generation; predictions are invalid"
        )
    _, final_training_artifact_hashes = validate_training_artifact_manifest(
        artifact_dir
    )
    if final_training_artifact_hashes != initial_training_artifact_hashes:
        raise RuntimeError(
            "Frozen train/validation/test/catalog files changed during generation; "
            "predictions are invalid"
        )
    final_adapter_provenance = peft_adapter_provenance(
        args.adapter_path, "generation_policy_adapter"
    )
    if final_adapter_provenance != initial_adapter_provenance:
        raise RuntimeError("Policy adapter changed during generation; predictions are invalid")
    final_training_provenance = adapter_run_config_provenance(
        args.adapter_path,
        "generation_policy_training_run",
        args.policy_run_config,
    )
    if final_training_provenance != initial_training_provenance:
        raise RuntimeError(
            "Policy training run_config changed during generation; predictions are invalid"
        )
    if base_model_provenance(args.model_name) != initial_base_model_provenance:
        raise RuntimeError("Base-model identity files changed during generation")
    config = {
        **vars(args),
        "metric_schema_version": 3,
        "decode_protocol": decode_protocol,
        "artifact_dir_resolved": str(artifact_dir),
        "model_name_resolved_or_identifier": _resolved_local_or_identifier(args.model_name),
        "adapter_path_resolved_or_identifier": _resolved_local_or_identifier(
            args.adapter_path
        ),
        "policy_adapter_provenance": initial_adapter_provenance,
        "policy_training_run_provenance": initial_training_provenance,
        "policy_training_compatibility": policy_training_compatibility,
        "base_model_provenance": initial_base_model_provenance,
        "training_seed": initial_training_provenance.get("training_seed"),
        "experimental_training_signature_sha256": initial_training_provenance.get(
            "experimental_training_signature_sha256"
        ),
        "binding_strength": initial_training_provenance.get("binding_strength"),
        "training_family": initial_training_provenance.get("training_family"),
        "training_neg_num": initial_training_provenance.get(
            "training_config", {}
        ).get("neg_num", "not_applicable"),
        "sft_initialization_adapter_sha256": initial_training_provenance.get(
            "sft_initialization_adapter_sha256"
        ),
        "sft_initialization_training_seed": initial_training_provenance.get(
            "sft_initialization_training_seed"
        ),
        "training_artifact_content_sha256": initial_training_provenance.get(
            "training_artifact_content_sha256"
        ),
        "training_control_signature_sha256": initial_training_provenance.get(
            "training_control_signature_sha256"
        ),
        "policy_adapter_sha256": (
            (initial_adapter_provenance or {}).get("content_sha256")
        ),
        "catalog_sha256": initial_hashes["catalog"],
        "split_sha256": initial_hashes["split"],
        "manifest_sha256": initial_hashes["manifest"],
        "predictions_sha256": sha256_file(output_path),
        "dataset": manifest.get("dataset"),
        "catalog_scope": catalog_scope_from_manifest(manifest),
        "catalog_definition": manifest.get("catalog_definition"),
        "library_versions": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "all_training_artifact_content_hashes_stable": True,
        "n_examples": len(rows),
        "n_full_split_examples": len(all_rows),
        "n_evaluated_examples": len(rows),
        "evaluated_ids_sha256": evaluated_ids_sha256,
        "formal_evaluation_eligible": formal_evaluation_eligible,
        "completed": True,
        "status": "completed",
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} examples to {output_path}")


if __name__ == "__main__":
    main()
