from copy import deepcopy

from dehallucination_sdpo.data import (
    experimental_training_config,
    sha256_json,
    training_implementation_provenance,
    validate_training_config_values,
    v2_method_family,
)


def _complete_v2_config():
    config = {
        "seed": 1958,
        "run_name": "toy",
        "model_name": "/model",
        "sft_adapter": "/sft",
        "artifact_dir": "/artifact",
        "output_dir": "/output",
        "trainer_resume": "",
        "wandb_project": "",
        "neg_num": 3,
        "preference_neg_num": 3,
        "rank_neg_num": 19,
        "slate_size": 20,
        "min_slate_size": 19,
        "slate_cardinality_mode": "per_example_full_prompt_slate",
        "slate_derivation_schema_version": 1,
        "rank_candidate_source": "frozen_prompt_candidates_minus_chosen",
        "rank_candidate_order": (
            "frozen_negative_pool_then_remaining_frozen_candidate_order"
        ),
        "preference_negative_source": "frozen_negative_pool_prefix_k",
        "slate_size_min": 19,
        "slate_size_max": 20,
        "rank_neg_num_min": 18,
        "rank_neg_num_max": 19,
        "slate_size_distribution": {
            "train": {"19": 1, "20": 1},
            "validation": {"19": 1, "20": 1},
        },
        "slate_padding_strategy": (
            "chosen_copy_in_capacity_slot_masked_from_all_objectives"
        ),
        "beta": 0.1,
        "lambda_nll": 0.0,
        "lambda_sequence_nll": 0.0,
        "lambda_floor": 0.0,
        "floor_margin": 0.0,
        "lambda_support": 0.03,
        "support_source": "on_policy",
        "support_prefix_mode": "all_alive",
        "support_ooc_only": False,
        "support_reduction": "trajectory_sum",
        "support_valid_set": "artifact_catalog",
        "support_catalog_scope": "observed_union",
        "support_catalog_provenance": {
            "origin": "artifact_catalog",
            "path": "/artifact/catalog.json",
            "sha256": "a" * 64,
            "size": 100,
            "scope": "observed_union",
            "authoritative_ex_ante": False,
        },
        "max_support_prefixes": 0,
        "support_warmup_steps": 0,
        "sample_max_new_tokens": 64,
        "sample_temperature": 1.0,
        "sample_top_p": 0.9,
        "sample_do_sample": True,
        "cutoff_len": 2048,
        "max_prompt_length": 1536,
        "max_response_length": 256,
        "batch_size": 4,
        "eval_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3.0,
        "learning_rate": 1e-5,
        "warmup_ratio": 0.05,
        "weight_decay": 0.0,
        "eval_step": 0.1,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "save_total_limit": 20,
        "max_steps": -1,
        "max_train_samples": 0,
        "max_validation_samples": 0,
        "load_in_4bit": True,
        "gradient_checkpointing": True,
        "lora_r": 32,
        "lora_alpha": 8,
        "lora_dropout": 0.1,
        "preference_micro_batch_size": 20,
        "cache_reference_logps": True,
        "objective_schema_version": 2,
        "training_entrypoint": "scripts/train_v2.py",
        "rank_loss": "policy_listnet",
        "lambda_rank": 0.1,
        "rank_temperature": 1.0,
        "slate_mass_scope": "current_slate",
        "slate_mass_valid_set": "prompt_slate",
        "slate_mass_mode": "dual",
        "lambda_slate_mass": 0.0,
        "slate_mass_budget": 0.01,
        "slate_mass_budget_rule": "fixed_nats",
        "slate_mass_dual_lr": 0.01,
        "slate_mass_dual_max": 100.0,
        "slate_mass_calibration_provenance": {
            "calibration_json_path": "/calibration.json",
            "calibration_json_sha256": "c" * 64,
            "candidate_scores_jsonl_sha256": "d" * 64,
            "ranking_metrics_json_sha256": "e" * 64,
            "policy_adapter_sha256": "f" * 64,
            "training_artifact_content_sha256": "1" * 64,
            "load_in_4bit": True,
            "n_validation_examples": 2,
            "sft_validation_mean_mass_nll_nats": 0.02,
            "selected_budget_nats": 0.01,
            "budget_selection_rule": "fixed_nats",
            "split": "validation",
            "slate_size": 20,
            "min_slate_size": 19,
            "max_slate_size": 20,
            "slate_cardinality_mode": "per_example_full_prompt_slate",
            "slate_size_distribution": {"19": 1, "20": 1},
            "score_definition": "raw_policy_response_total_logp_including_eos",
            "score_batching": "prompt_slate",
            "score_batch_size": 20,
            "score_batch_size_semantics": "maximum_prompt_slate_width",
            "prompt_slate_padding": (
                "chosen_copy_to_fixed_capacity_discarded_after_forward"
            ),
        },
        "candidate_forward_mode": "zero_dropout",
        "candidate_batch_layout": "example_major_complete_response_set",
        "full_slate_diagnostics": True,
        "effective_adapter_config": {
            "r": 32,
            "lora_alpha": 8.0,
            "lora_dropout": 0.1,
            "target_modules": ["q_proj"],
            "source": "/sft/adapter_config.json",
        },
        "dropout_override": {"mode": "zero_all_torch_dropout"},
        "determinism_probe": {
            "passed": True,
            "probe_slate_sizes": [19, 20],
        },
        "slate_validation": {
            "n_examples": 4,
            "train_examples": 2,
            "validation_examples": 2,
            "slate_size": 20,
            "slate_size_min": 19,
            "slate_size_max": 20,
            "slate_size_distribution": {
                "train": {"19": 1, "20": 1},
                "validation": {"19": 1, "20": 1},
            },
            "effective_slate_size_distribution": {
                "train": {"19": 1, "20": 1},
                "validation": {"19": 1, "20": 1},
            },
            "duplicate_surface_slates": 0,
            "duplicate_token_event_slates": 0,
            "truncated_responses": 0,
            "chosen_occurrence_violations": 0,
            "preference_pool_violations": 0,
            "masked_padding_violations": 0,
        },
        "sequence_score_definition": {
            "response_only": True,
            "includes_eos": True,
            "length_normalized": False,
            "reference_relative": False,
        },
        "rank_mass_identity": "not_equal_weight_fixed_tau1_identity",
        "max_grad_norm": 0.3,
        "lr_scheduler_type": "cosine",
        "optimizer_name": "paged_adamw_32bit",
        "effective_global_batch_size": 16,
        "checkpoint_selection": "final",
        "selected_checkpoint_step": 10,
        "selected_checkpoint_reason": "prespecified_final_optimizer_step",
        "resume_history": [],
        "training_input_snapshot": {
            "training_artifact_content_sha256": "1" * 64,
            "input_adapters": {
                "sft_adapter": {"adapter_content_sha256": "f" * 64}
            },
        },
    }
    config["method_family"] = v2_method_family(config)
    state = {"schema_version": 1, "trainer_global_step": 10}
    config["final_v2_state"] = state
    config["final_v2_state_sha256"] = sha256_json(state)
    return config


def test_v2_config_validation_and_method_family_are_bound():
    config = _complete_v2_config()
    validate_training_config_values(config)
    assert config["method_family"] == (
        "v2_dehall_sdpo_k3_lpr_full_slate_dual_mass_full_slate"
    )
    broken = deepcopy(config)
    broken["method_family"] = "v2_sdpo_k3_compute_matched"
    try:
        validate_training_config_values(broken)
    except ValueError as error:
        assert "method_family" in str(error)
    else:
        raise AssertionError("Mislabeled v2 method was accepted")

    broken_effective = deepcopy(config)
    broken_effective["slate_validation"][
        "effective_slate_size_distribution"
    ]["validation"] = {"20": 1}
    try:
        validate_training_config_values(broken_effective)
    except ValueError as error:
        assert "effective validation count" in str(error)
    else:
        raise AssertionError("A truncated formal validation distribution was accepted")

    broken_binding = deepcopy(config)
    broken_binding["training_input_snapshot"]["input_adapters"]["sft_adapter"][
        "adapter_content_sha256"
    ] = "0" * 64
    try:
        validate_training_config_values(broken_binding)
    except ValueError as error:
        assert "bound SFT validation calibration" in str(error)
    else:
        raise AssertionError("A calibration bound to another SFT adapter was accepted")

    adaptive = _complete_v2_config()
    adaptive["slate_mass_budget_rule"] = "preserve_sft_validation_mean"
    adaptive["slate_mass_budget"] = 0.02
    adaptive["slate_mass_calibration_provenance"][
        "budget_selection_rule"
    ] = "preserve_sft_validation_mean"
    adaptive["slate_mass_calibration_provenance"]["selected_budget_nats"] = 0.02
    validate_training_config_values(adaptive)
    adaptive["slate_mass_calibration_provenance"]["selected_budget_nats"] = 0.019
    adaptive["slate_mass_budget"] = 0.019
    try:
        validate_training_config_values(adaptive)
    except ValueError as error:
        assert "SFT validation mean" in str(error)
    else:
        raise AssertionError("A forged preserve-SFT-mean calibration was accepted")


def test_v2_signature_tracks_objectives_but_not_adapter_source_path():
    config = _complete_v2_config()
    baseline = experimental_training_config(config)
    relocated = deepcopy(config)
    relocated["effective_adapter_config"]["source"] = "/another/seed/path/adapter_config.json"
    relocated["effective_adapter_config"]["adapter_config_sha256"] = "f" * 64
    relocated["support_catalog_provenance"]["path"] = "/another/catalog.json"
    relocated["slate_mass_calibration_provenance"][
        "calibration_json_path"
    ] = "/another/calibration.json"
    assert experimental_training_config(relocated) == baseline
    for field, value in (
        ("lambda_rank", 0.2),
        ("slate_mass_budget", 0.02),
        ("slate_mass_dual_lr", 0.02),
        ("rank_temperature", 0.8),
    ):
        changed = deepcopy(config)
        changed[field] = value
        assert experimental_training_config(changed) != baseline


def test_v2_signature_separates_seed_evidence_from_arm_definition():
    config = _complete_v2_config()
    config["slate_mass_budget_rule"] = "preserve_sft_validation_mean"
    config["slate_mass_budget"] = 0.02
    calibration = config["slate_mass_calibration_provenance"]
    calibration["budget_selection_rule"] = "preserve_sft_validation_mean"
    calibration["selected_budget_nats"] = 0.02
    config["determinism_probe"] = {
        "passed": True,
        "training_mode": True,
        "probe_responses": 20,
        "micro_batch_sizes_compared": [1, 20],
        "same_partition_repeat_max_abs": 0.0,
        "cross_partition_diagnostic_max_abs": 1e-4,
        "full_slate_log_mass_max": -0.1,
        "absolute_repeat_tolerance": 1e-5,
        "cross_partition_is_diagnostic_only": True,
    }
    baseline = experimental_training_config(config)

    another_seed = deepcopy(config)
    another_seed["seed"] = 2025
    another_seed["slate_mass_budget"] = 0.03
    other_calibration = another_seed["slate_mass_calibration_provenance"]
    other_calibration["selected_budget_nats"] = 0.03
    other_calibration["sft_validation_mean_mass_nll_nats"] = 0.03
    other_calibration["calibration_json_sha256"] = "2" * 64
    other_calibration["candidate_scores_jsonl_sha256"] = "3" * 64
    other_calibration["ranking_metrics_json_sha256"] = "4" * 64
    other_calibration["policy_adapter_sha256"] = "5" * 64
    another_seed["determinism_probe"]["cross_partition_diagnostic_max_abs"] = 9e-4
    another_seed["determinism_probe"]["full_slate_log_mass_max"] = -0.2
    assert experimental_training_config(another_seed) == baseline

    different_rule = deepcopy(config)
    different_rule["slate_mass_budget_rule"] = "fixed_nats"
    different_rule["slate_mass_calibration_provenance"][
        "budget_selection_rule"
    ] = "fixed_nats"
    assert experimental_training_config(different_rule) != baseline


def test_v2_implementation_provenance_hashes_actual_v2_and_parent_code():
    provenance = training_implementation_provenance(
        {"neg_num": 3, "objective_schema_version": 2}
    )
    paths = {entry["path_relative_to_project"] for entry in provenance["files"]}
    required = {
        "scripts/train_v2.py",
        "dehallucination_sdpo/trainer_v2.py",
        "dehallucination_sdpo/losses_v2.py",
        "dehallucination_sdpo/data_v2.py",
        "dehallucination_sdpo/models_v2.py",
        "dehallucination_sdpo/trainer.py",
        "dehallucination_sdpo/losses.py",
    }
    assert required <= paths
