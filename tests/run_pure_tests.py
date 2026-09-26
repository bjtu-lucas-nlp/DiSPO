#!/usr/bin/env python3
"""Dependency-light runner for environments without pytest."""
from pathlib import Path
import tempfile

from test_collator import (
    test_collator_masks_prompt_appends_eos_and_left_pads_generation_prompts,
    test_sft_and_preference_chosen_sequences_are_identical,
    test_v2_collator_preserves_mixed_full_slate_masks_and_padding_contract,
)
from test_data import (
    test_adapter_run_config_provenance_records_true_training_seed,
    test_manifest_validation_and_catalog_scope_are_fail_fast,
    test_materialization_matches_sft_prompt_key_and_nests_negatives,
    test_peft_adapter_provenance_changes_with_weights,
    test_policy_manifest_binds_adapter_run_config_model_and_artifact,
    test_base_model_identity_changes_with_actual_weight_content,
    test_bind_config_lookup_never_silently_falls_back_or_guesses,
    test_seed_invariant_training_signature_detects_real_hyperparameter_drift,
    test_legacy_snapshot_relocation_ignores_paths_but_not_content_identity,
)
from test_evaluate import (
    test_canonical_match_does_not_hide_strict_violation,
    test_evaluation_rejects_a_slate_outside_its_catalog,
    test_evaluate_cli_verifies_frozen_inputs_and_prediction_hash,
    test_generation_partitions_are_mutually_exclusive,
    test_prefix_micro_summary_is_ratio_of_global_sums,
    test_sample_rates_are_order_invariant_and_have_no_ranking_metrics,
    test_shared_cluster_bootstrap_gives_identical_ci_for_identical_metrics,
)
from test_generate import (
    test_generation_binding_rejects_wrong_model_or_artifact,
    test_generation_protocol_uses_actual_beam_width_and_validates_sampling,
    test_trim_uses_eos_boundary_and_preserves_no_eos_pad_tokens,
)
from test_inference import test_unified_inference_builds_all_protocols
from test_losses import (
    test_log_allowed_mass_is_zero_when_all_tokens_allowed,
    test_sdpo_k1_equals_pairwise_dpo,
    test_sdpo_matches_closed_form_and_is_stable,
    test_support_loss_mass_and_gradient_direction,
)
from test_trie import test_state_selection_keeps_exit_boundary, test_trie_accepts_only_terminal_eos_and_reports_first_exit
from test_ranking import (
    test_ranking_metrics_match_hand_computation,
    test_ranking_validation_requires_eos_and_rejects_token_collisions,
    test_reward_reference_is_verified_by_manifest_content_not_path,
    test_candidate_scorer_matches_trainer_preference_forward,
    test_sequence_scorer_masks_prompt_and_padding_but_includes_eos,
    test_stable_rank_uses_original_slate_index_for_exact_ties,
    test_prompt_slate_scoring_never_mixes_or_splits_prompts,
)
from test_statistics import (
    test_crossed_bootstrap_uses_one_shared_user_resample_across_seeds,
    test_exact_seed_sign_flip_uses_training_seed_as_experimental_unit,
    test_paired_compare_rejects_checkpoint_reused_across_training_seeds,
    test_paired_compare_rejects_protocol_mismatch,
    test_paired_compare_rejects_training_signature_drift_across_seeds,
)
from test_results_builder import (
    test_aggregation_rejects_one_checkpoint_counted_as_two_training_seeds,
    test_aggregation_never_merges_catalog_scopes_or_hashes,
    test_aggregation_rejects_mixed_training_signatures_across_seeds,
    test_join_reports_missing_pairs_and_single_k_does_not_draw,
    test_first_exit_plot_uses_bound_model_and_split_identity,
    test_registry_cannot_reuse_one_metrics_file_as_two_seeds,
    test_registry_rejects_checkpoint_reuse_across_different_groups,
    test_training_objective_signature_maps_canonical_method_families,
)
from test_v2_objectives import (
    test_v2_dual_update_direction_projection_and_validation,
    test_v2_exact_mass_closed_form_gradient_risk_and_jensen_bound,
    test_v2_k3_preference_is_isolated_from_rank_only_negatives,
    test_v2_lpr20_equal_scores_loss_and_gradient_are_exact,
    test_v2_lpr20_matches_closed_form_and_k1_dpo_form,
    test_v2_lpr_is_shift_invariant_stable_and_hard_negative_aware,
    test_v2_lpr_upper_bounds_pessimistic_rank_indicators,
    test_v2_mass_roundoff_clamp_preserves_gradient_and_rejects_real_overflow,
    test_v2_rank_mass_identity_and_absolute_anchor,
    test_v2_masked_19_item_slate_excludes_padding_from_every_objective,
)
from test_v2_data import (
    test_v2_data_keeps_legacy_k3_order_but_exposes_all_19,
    test_v2_data_rejects_invalid_candidates_or_frozen_preference_pool,
    test_v2_data_recovers_full_19_item_slate_from_frozen_k3_pool,
    test_v2_effective_adapter_config_handles_string_targets_and_hashes_source,
    test_v2_support_catalog_is_content_bound_and_covers_every_slate,
    test_v2_mass_calibration_is_bound_to_sft_artifact_and_source_files,
    test_v2_tokenized_slates_require_unique_complete_untruncated_events,
)
from test_v2_models import (
    test_v2_dropout_assertion_fails_before_override,
    test_v2_zero_dropout_override_is_auditable_and_deterministic,
)
from test_v2_provenance import (
    test_v2_config_validation_and_method_family_are_bound,
    test_v2_implementation_provenance_hashes_actual_v2_and_parent_code,
    test_v2_signature_separates_seed_evidence_from_arm_definition,
    test_v2_signature_tracks_objectives_but_not_adapter_source_path,
)
from test_v2_trainer_state import (
    test_v2_checkpoint_state_requires_matching_hf_global_step,
    test_v2_dual_accumulates_microbatches_and_updates_once_per_primal_step,
    test_v2_response_key_partition_keeps_k3_and_rank19_separate,
    test_v2_sequence_forward_is_example_major_and_preserves_response_mapping,
    test_v2_skipped_primal_step_discards_dual_observations,
)
from test_v2_calibration import (
    test_v2_mass_calibration_accepts_mixed_19_20_full_slates,
    test_v2_mass_calibration_distinguishes_empirical_risk_and_jensen_bound,
    test_v2_mass_calibration_requires_bound_prompt_slate_scoring,
)
from test_v2_commands import (
    test_ranking_wrapper_explicitly_forwards_batching_protocol,
    test_v2_wrapper_emits_each_objective_flag_once_for_every_arm,
)
from test_slate_mass_sampling import (
    test_exact_mass_sampling_uses_token_events_including_eos,
)


def main() -> None:
    tests = [
        test_collator_masks_prompt_appends_eos_and_left_pads_generation_prompts,
        test_sft_and_preference_chosen_sequences_are_identical,
        test_v2_collator_preserves_mixed_full_slate_masks_and_padding_contract,
        test_generation_partitions_are_mutually_exclusive,
        test_canonical_match_does_not_hide_strict_violation,
        test_sample_rates_are_order_invariant_and_have_no_ranking_metrics,
        test_shared_cluster_bootstrap_gives_identical_ci_for_identical_metrics,
        test_prefix_micro_summary_is_ratio_of_global_sums,
        test_trim_uses_eos_boundary_and_preserves_no_eos_pad_tokens,
        test_generation_protocol_uses_actual_beam_width_and_validates_sampling,
        test_evaluation_rejects_a_slate_outside_its_catalog,
        test_sequence_scorer_masks_prompt_and_padding_but_includes_eos,
        test_candidate_scorer_matches_trainer_preference_forward,
        test_ranking_metrics_match_hand_computation,
        test_stable_rank_uses_original_slate_index_for_exact_ties,
        test_prompt_slate_scoring_never_mixes_or_splits_prompts,
        test_ranking_validation_requires_eos_and_rejects_token_collisions,
        test_reward_reference_is_verified_by_manifest_content_not_path,
        test_exact_seed_sign_flip_uses_training_seed_as_experimental_unit,
        test_crossed_bootstrap_uses_one_shared_user_resample_across_seeds,
        test_aggregation_never_merges_catalog_scopes_or_hashes,
        test_aggregation_rejects_one_checkpoint_counted_as_two_training_seeds,
        test_aggregation_rejects_mixed_training_signatures_across_seeds,
        test_training_objective_signature_maps_canonical_method_families,
        test_seed_invariant_training_signature_detects_real_hyperparameter_drift,
        test_legacy_snapshot_relocation_ignores_paths_but_not_content_identity,
        test_log_allowed_mass_is_zero_when_all_tokens_allowed,
        test_sdpo_k1_equals_pairwise_dpo,
        test_sdpo_matches_closed_form_and_is_stable,
        test_support_loss_mass_and_gradient_direction,
        test_state_selection_keeps_exit_boundary,
        test_trie_accepts_only_terminal_eos_and_reports_first_exit,
        test_v2_dual_update_direction_projection_and_validation,
        test_v2_exact_mass_closed_form_gradient_risk_and_jensen_bound,
        test_v2_k3_preference_is_isolated_from_rank_only_negatives,
        test_v2_lpr20_equal_scores_loss_and_gradient_are_exact,
        test_v2_lpr20_matches_closed_form_and_k1_dpo_form,
        test_v2_lpr_is_shift_invariant_stable_and_hard_negative_aware,
        test_v2_lpr_upper_bounds_pessimistic_rank_indicators,
        test_v2_mass_roundoff_clamp_preserves_gradient_and_rejects_real_overflow,
        test_v2_rank_mass_identity_and_absolute_anchor,
        test_v2_masked_19_item_slate_excludes_padding_from_every_objective,
        test_v2_data_keeps_legacy_k3_order_but_exposes_all_19,
        test_v2_data_rejects_invalid_candidates_or_frozen_preference_pool,
        test_v2_data_recovers_full_19_item_slate_from_frozen_k3_pool,
        test_v2_tokenized_slates_require_unique_complete_untruncated_events,
        test_v2_dropout_assertion_fails_before_override,
        test_v2_zero_dropout_override_is_auditable_and_deterministic,
        test_v2_config_validation_and_method_family_are_bound,
        test_v2_implementation_provenance_hashes_actual_v2_and_parent_code,
        test_v2_signature_separates_seed_evidence_from_arm_definition,
        test_v2_signature_tracks_objectives_but_not_adapter_source_path,
        test_v2_dual_accumulates_microbatches_and_updates_once_per_primal_step,
        test_v2_response_key_partition_keeps_k3_and_rank19_separate,
        test_v2_sequence_forward_is_example_major_and_preserves_response_mapping,
        test_v2_skipped_primal_step_discards_dual_observations,
        test_v2_mass_calibration_distinguishes_empirical_risk_and_jensen_bound,
        test_v2_mass_calibration_accepts_mixed_19_20_full_slates,
        test_ranking_wrapper_explicitly_forwards_batching_protocol,
        test_v2_wrapper_emits_each_objective_flag_once_for_every_arm,
        test_exact_mass_sampling_uses_token_events_including_eos,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_test_") as directory:
        test_materialization_matches_sft_prompt_key_and_nests_negatives(Path(directory))
    print("PASS test_materialization_matches_sft_prompt_key_and_nests_negatives")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_manifest_test_") as directory:
        test_manifest_validation_and_catalog_scope_are_fail_fast(Path(directory))
    print("PASS test_manifest_validation_and_catalog_scope_are_fail_fast")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_generation_binding_test_") as directory:
        test_generation_binding_rejects_wrong_model_or_artifact(Path(directory))
    print("PASS test_generation_binding_rejects_wrong_model_or_artifact")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_inference_facade_test_") as directory:
        test_unified_inference_builds_all_protocols(Path(directory))
    print("PASS test_unified_inference_builds_all_protocols")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_eval_cli_test_") as directory:
        test_evaluate_cli_verifies_frozen_inputs_and_prediction_hash(Path(directory))
    print("PASS test_evaluate_cli_verifies_frozen_inputs_and_prediction_hash")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_adapter_hash_test_") as directory:
        test_peft_adapter_provenance_changes_with_weights(Path(directory))
    print("PASS test_peft_adapter_provenance_changes_with_weights")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_base_hash_test_") as directory:
        test_base_model_identity_changes_with_actual_weight_content(Path(directory))
    print("PASS test_base_model_identity_changes_with_actual_weight_content")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_bind_lookup_test_") as directory:
        test_bind_config_lookup_never_silently_falls_back_or_guesses(Path(directory))
    print("PASS test_bind_config_lookup_never_silently_falls_back_or_guesses")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_run_config_test_") as directory:
        test_adapter_run_config_provenance_records_true_training_seed(Path(directory))
    print("PASS test_adapter_run_config_provenance_records_true_training_seed")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_policy_manifest_test_") as directory:
        test_policy_manifest_binds_adapter_run_config_model_and_artifact(
            Path(directory)
        )
    print("PASS test_policy_manifest_binds_adapter_run_config_model_and_artifact")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_result_builder_test_") as directory:
        test_join_reports_missing_pairs_and_single_k_does_not_draw(Path(directory))
        test_registry_cannot_reuse_one_metrics_file_as_two_seeds(Path(directory))
        test_registry_rejects_checkpoint_reuse_across_different_groups(
            Path(directory)
        )
        test_first_exit_plot_uses_bound_model_and_split_identity(Path(directory))
    print("PASS test_join_reports_missing_pairs_and_single_k_does_not_draw")
    print("PASS test_registry_cannot_reuse_one_metrics_file_as_two_seeds")
    print("PASS test_registry_rejects_checkpoint_reuse_across_different_groups")
    print("PASS test_first_exit_plot_uses_bound_model_and_split_identity")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_paired_test_") as directory:
        test_paired_compare_rejects_protocol_mismatch(Path(directory))
    print("PASS test_paired_compare_rejects_protocol_mismatch")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_seed_identity_test_") as directory:
        test_paired_compare_rejects_checkpoint_reused_across_training_seeds(
            Path(directory)
        )
    print("PASS test_paired_compare_rejects_checkpoint_reused_across_training_seeds")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_signature_test_") as directory:
        test_paired_compare_rejects_training_signature_drift_across_seeds(
            Path(directory)
        )
    print("PASS test_paired_compare_rejects_training_signature_drift_across_seeds")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_v2_adapter_config_test_") as directory:
        test_v2_effective_adapter_config_handles_string_targets_and_hashes_source(
            Path(directory)
        )
    print("PASS test_v2_effective_adapter_config_handles_string_targets_and_hashes_source")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_v2_support_catalog_test_") as directory:
        test_v2_support_catalog_is_content_bound_and_covers_every_slate(
            Path(directory)
        )
    print("PASS test_v2_support_catalog_is_content_bound_and_covers_every_slate")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_v2_mass_binding_test_") as directory:
        test_v2_mass_calibration_is_bound_to_sft_artifact_and_source_files(
            Path(directory)
        )
    print("PASS test_v2_mass_calibration_is_bound_to_sft_artifact_and_source_files")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_v2_state_test_") as directory:
        test_v2_checkpoint_state_requires_matching_hf_global_step(Path(directory))
    print("PASS test_v2_checkpoint_state_requires_matching_hf_global_step")
    with tempfile.TemporaryDirectory(prefix="dehall_sdpo_v2_calibration_test_") as directory:
        test_v2_mass_calibration_requires_bound_prompt_slate_scoring(Path(directory))
    print("PASS test_v2_mass_calibration_requires_bound_prompt_slate_scoring")
    print(f"PASS all {len(tests) + 22} pure tests")


if __name__ == "__main__":
    main()
