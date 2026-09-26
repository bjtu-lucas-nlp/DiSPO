"""Independent DeHall-SDPO v2 trainer.

V1 remains untouched in ``trainer.py``.  V2 separates three score spaces:

* K-way reference-relative SDPO preference optimization;
* raw-policy ranking over the complete 20-item slate;
* exact raw-policy probability mass of that complete slate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import weakref
from typing import Any, Dict, List, Literal, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import TrainerCallback

from .losses import sdpo_loss
from .losses_v2 import (
    MASS_LOG_TOLERANCE,
    exact_slate_mass_loss,
    pessimistic_positive_rank,
    policy_listwise_loss,
    projected_dual_update,
)
from .models_v2 import assert_training_dropout_zero
from .trainer import DehallucinationSDPOTrainer, pad_right


class _V2StateCallback(TrainerCallback):
    """Update dual state at optimizer boundaries and bind it to checkpoints."""

    def __init__(self, trainer: "DehallucinationSDPOV2Trainer") -> None:
        self._trainer = weakref.ref(trainer)

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self._trainer()
        if trainer is not None:
            trainer._validate_loaded_v2_step(int(state.global_step))
        return control

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self._trainer()
        if trainer is not None:
            trainer._finish_primal_step(int(state.global_step))
        return control

    def on_save(self, args, state, control, **kwargs):
        trainer = self._trainer()
        if trainer is not None:
            checkpoint = Path(args.output_dir) / f"checkpoint-{int(state.global_step)}"
            trainer.save_v2_state(checkpoint)
        return control


class DehallucinationSDPOV2Trainer(DehallucinationSDPOTrainer):
    """V2 trainer with compute-matched K-pref/K-rank separation."""

    V2_STATE_NAME = "dehall_v2_state.json"

    def __init__(
        self,
        *args,
        preference_neg_num: int,
        rank_neg_num: int,
        slate_size: int = 20,
        rank_loss: str = "none",
        lambda_rank: float = 0.0,
        rank_temperature: float = 1.0,
        lambda_sequence_nll: float = 0.0,
        slate_mass_mode: str = "none",
        lambda_slate_mass: float = 0.0,
        slate_mass_budget: float = 0.0,
        slate_mass_dual_lr: float = 0.01,
        slate_mass_dual_max: float = 100.0,
        candidate_forward_mode: str = "zero_dropout",
        **kwargs,
    ) -> None:
        if preference_neg_num <= 0 or rank_neg_num <= 0:
            raise ValueError("preference_neg_num and rank_neg_num must be positive")
        if rank_neg_num != slate_size - 1:
            raise ValueError("V2 requires rank_neg_num == slate_size - 1")
        if preference_neg_num > rank_neg_num:
            raise ValueError("preference_neg_num cannot exceed rank_neg_num")
        if rank_loss not in {"none", "policy_listnet"}:
            raise ValueError("rank_loss must be none or policy_listnet")
        if lambda_rank < 0 or lambda_sequence_nll < 0:
            raise ValueError("rank/NLL weights must be non-negative")
        if (lambda_rank > 0) != (rank_loss == "policy_listnet"):
            raise ValueError("positive lambda_rank requires rank_loss=policy_listnet and vice versa")
        if not math.isfinite(rank_temperature) or rank_temperature <= 0:
            raise ValueError("rank_temperature must be finite and positive")
        if slate_mass_mode not in {"none", "fixed", "dual"}:
            raise ValueError("slate_mass_mode must be none, fixed, or dual")
        numeric = [
            lambda_slate_mass,
            slate_mass_budget,
            slate_mass_dual_lr,
            slate_mass_dual_max,
        ]
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("slate-mass hyperparameters must be finite")
        if min(lambda_slate_mass, slate_mass_budget) < 0:
            raise ValueError("slate-mass weight/constraint budget must be non-negative")
        if slate_mass_dual_lr <= 0 or slate_mass_dual_max <= 0:
            raise ValueError("dual learning rate and maximum must be positive")
        if lambda_slate_mass > slate_mass_dual_max:
            raise ValueError("initial/fixed slate-mass weight exceeds dual maximum")
        if slate_mass_mode == "none" and lambda_slate_mass != 0:
            raise ValueError("slate_mass_mode=none requires lambda_slate_mass=0")
        if slate_mass_mode == "fixed" and lambda_slate_mass <= 0:
            raise ValueError("slate_mass_mode=fixed requires lambda_slate_mass>0")
        if candidate_forward_mode not in {"zero_dropout", "train"}:
            raise ValueError("candidate_forward_mode must be zero_dropout or train")
        if slate_mass_mode != "none" and candidate_forward_mode != "zero_dropout":
            raise ValueError("Exact slate mass requires candidate_forward_mode=zero_dropout")
        if candidate_forward_mode != "zero_dropout":
            raise ValueError("Formal v2 training requires candidate_forward_mode=zero_dropout")
        configured_micro_batch = int(kwargs.get("preference_micro_batch_size", 0))
        preference_width = int(preference_neg_num) + 1
        if (
            configured_micro_batch < int(slate_size)
            or configured_micro_batch % int(slate_size) != 0
            or configured_micro_batch % preference_width != 0
        ):
            raise ValueError(
                "V2 preference_micro_batch_size must be at least slate_size and a "
                "multiple of both slate_size and preference_neg_num+1. This keeps "
                "every prompt's shared candidate prefixes in one forward call."
            )
        if bool(getattr(kwargs.get("args"), "load_best_model_at_end", False)):
            raise ValueError("V2 requires final-step checkpoints; disable load_best_model_at_end")

        self.preference_neg_num = int(preference_neg_num)
        self.rank_neg_num = int(rank_neg_num)
        self.slate_size = int(slate_size)
        self.rank_loss_name = rank_loss
        self.lambda_rank = float(lambda_rank)
        self.rank_temperature = float(rank_temperature)
        self.lambda_sequence_nll = float(lambda_sequence_nll)
        self.slate_mass_mode = slate_mass_mode
        self.lambda_slate_mass = float(lambda_slate_mass)
        self.slate_mass_budget = float(slate_mass_budget)
        self.slate_mass_dual_lr = float(slate_mass_dual_lr)
        self.slate_mass_dual_max = float(slate_mass_dual_max)
        self.candidate_forward_mode = candidate_forward_mode
        self._dual_value = float(lambda_slate_mass)
        self._dual_updates = 0
        self._dual_at_cap_updates = 0
        self._dual_pending_sum = 0.0
        self._dual_pending_count = 0.0
        self._dual_last_global_mass_loss = 0.0
        self._dual_last_violation = 0.0
        self._dual_skipped_primal_steps = 0
        self._v2_last_finished_step = 0
        self._v2_loaded_checkpoint_step = None

        super().__init__(*args, **kwargs)
        assert_training_dropout_zero(self.model)
        self.add_callback(_V2StateCallback(self))

    def _all_rejected_keys(self, batch: Dict[str, Any]) -> List[str]:
        return super()._rejected_keys(batch)

    def _response_keys(self, batch: Dict[str, Any], negative_count: int) -> List[str]:
        rejected = self._all_rejected_keys(batch)
        expected = [f"rejected{index}" for index in range(1, self.rank_neg_num + 1)]
        if rejected != expected:
            raise ValueError(
                "V2 batch response branches must be exactly "
                f"{expected}; found {rejected}"
            )
        if negative_count > len(rejected):
            raise ValueError("Requested more response keys than the batch provides")
        return ["chosen"] + rejected[:negative_count]

    def _validated_response_mask(
        self,
        batch: Dict[str, Any],
        response_keys: Sequence[str],
    ) -> torch.Tensor:
        mask = batch.get("response_mask")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise ValueError("V2 batch requires a boolean response_mask tensor")
        batch_size = int(batch["chosen_input_ids"].shape[0])
        if tuple(mask.shape) != (batch_size, self.slate_size):
            raise ValueError(
                "response_mask must have shape "
                f"[{batch_size}, {self.slate_size}], found {tuple(mask.shape)}"
            )
        if len(response_keys) > self.slate_size:
            raise ValueError("response key count exceeds the v2 slate capacity")
        selected = mask[:, : len(response_keys)]
        if not bool(selected[:, 0].all()) or bool((selected.sum(1) < 2).any()):
            raise ValueError("Every scored v2 response set needs a valid chosen and negative")
        full_sizes = mask.sum(1)
        recorded = batch.get("actual_slate_size")
        if not isinstance(recorded, torch.Tensor) or recorded.shape != full_sizes.shape:
            raise ValueError("V2 batch requires actual_slate_size for every example")
        if not torch.equal(recorded.to(full_sizes.device), full_sizes):
            raise ValueError("actual_slate_size and response_mask disagree")
        expected_prefix = (
            torch.arange(self.slate_size, device=mask.device)[None, :]
            < full_sizes[:, None]
        )
        if not torch.equal(mask, expected_prefix):
            raise ValueError("Valid v2 response slots must form one contiguous prefix")
        if not bool(mask[:, : self.preference_neg_num + 1].all()):
            raise ValueError("A frozen preference response is masked from the v2 batch")
        return selected

    def _sequence_forward(
        self,
        model,
        batch: Dict[str, Any],
        response_keys: Sequence[str],
    ) -> Dict[str, torch.Tensor]:
        """Score selected responses exactly as the inference ranking scorer."""

        max_length = max(batch[f"{key}_input_ids"].shape[1] for key in response_keys)
        input_parts, attention_parts, label_parts = [], [], []
        batch_size = int(batch[f"{response_keys[0]}_input_ids"].shape[0])
        for key in response_keys:
            size = batch[f"{key}_input_ids"].shape[0]
            if int(size) != batch_size:
                raise ValueError("All response branches must have the same batch size")
            input_parts.append(
                pad_right(batch[f"{key}_input_ids"], max_length, self.padding_value)
            )
            attention_parts.append(
                pad_right(batch[f"{key}_attention_mask"], max_length, 0)
            )
            label_parts.append(
                pad_right(batch[f"{key}_labels"], max_length, self.label_pad_token_id)
            )
        # Example-major layout keeps all response branches of one prompt
        # contiguous. With a configured micro-batch divisible by the response
        # width, no shared prompt/response prefix is split across model calls.
        response_width = len(response_keys)
        input_ids = torch.stack(input_parts, dim=1).reshape(
            batch_size * response_width, max_length
        )
        attention = torch.stack(attention_parts, dim=1).reshape(
            batch_size * response_width, max_length
        )
        labels = torch.stack(label_parts, dim=1).reshape(
            batch_size * response_width, max_length
        )
        summed_parts, count_parts = [], []
        for offset in range(0, input_ids.shape[0], self.preference_micro_batch_size):
            stop = offset + self.preference_micro_batch_size
            chunk_labels = labels[offset:stop, 1:]
            mask = chunk_labels != self.label_pad_token_id
            counts = mask.sum(-1)
            if bool((counts <= 0).any()):
                raise ValueError("A response has no scored tokens")
            raw_logits = model(
                input_ids=input_ids[offset:stop],
                attention_mask=attention[offset:stop],
            ).logits[:, :-1]
            selected_logits = raw_logits[mask].float()
            target_ids = chunk_labels[mask]
            token_logps = selected_logits.gather(1, target_ids[:, None]).squeeze(1)
            token_logps = token_logps - torch.logsumexp(selected_logits, dim=1)
            sequence_index = torch.arange(
                chunk_labels.shape[0], device=chunk_labels.device
            )[:, None].expand_as(mask)[mask]
            chunk_sums = torch.zeros(
                chunk_labels.shape[0], dtype=token_logps.dtype, device=token_logps.device
            ).scatter_add(0, sequence_index, token_logps)
            summed_parts.append(chunk_sums)
            count_parts.append(counts)
        summed = torch.cat(summed_parts).reshape(batch_size, response_width)
        counts = torch.cat(count_parts).reshape(batch_size, response_width)
        result: Dict[str, torch.Tensor] = {}
        for column, key in enumerate(response_keys):
            result[f"{key}_logps"] = summed[:, column]
            result[f"{key}_counts"] = counts[:, column].float()
        return result

    def _reference_forward_v2(
        self,
        batch: Dict[str, Any],
        response_keys: Sequence[str],
    ) -> Dict[str, torch.Tensor]:
        ids = [str(value) for value in batch["id"]]
        complete = self.cache_reference_logps and all(
            (example_id, key) in self._reference_cache
            for example_id in ids
            for key in response_keys
        )
        if complete:
            device = batch["chosen_input_ids"].device
            return {
                f"{key}_logps": torch.tensor(
                    [self._reference_cache[(example_id, key)] for example_id in ids],
                    dtype=torch.float32,
                    device=device,
                )
                for key in response_keys
            }
        with torch.no_grad():
            result = self._sequence_forward(self.ref_model, batch, response_keys)
        if self.cache_reference_logps:
            for key in response_keys:
                values = result[f"{key}_logps"].detach().float().cpu().tolist()
                for example_id, value in zip(ids, values):
                    self._reference_cache[(example_id, key)] = float(value)
        return result

    @torch.no_grad()
    def assert_candidate_scoring_deterministic(
        self,
        batch: Dict[str, Any],
        *,
        atol: float = 1e-5,
        probe_negative_count: int | None = None,
    ) -> Dict[str, float]:
        """Startup oracle for the coherent-policy exact-mass assumption."""

        assert_training_dropout_zero(self.model)
        if probe_negative_count is None:
            probe_negative_count = self.rank_neg_num
        if probe_negative_count <= 0 or probe_negative_count > self.rank_neg_num:
            raise ValueError("Invalid deterministic-probe negative count")
        keys = self._response_keys(batch, probe_negative_count)
        original_micro_batch = self.preference_micro_batch_size
        was_training = self.model.training
        self.model.train()
        try:
            first = self._sequence_forward(self.model, batch, keys)
            second = self._sequence_forward(self.model, batch, keys)
            self.preference_micro_batch_size = 1
            micro_one = self._sequence_forward(self.model, batch, keys)
        finally:
            self.preference_micro_batch_size = original_micro_batch
            if not was_training:
                self.model.eval()
        repeated_max_abs = 0.0
        cross_partition_max_abs = 0.0
        for key in keys:
            name = f"{key}_logps"
            repeated_difference = float(
                (first[name] - second[name]).detach().abs().max().item()
            )
            cross_difference = float(
                (first[name] - micro_one[name]).detach().abs().max().item()
            )
            repeated_max_abs = max(repeated_max_abs, repeated_difference)
            cross_partition_max_abs = max(
                cross_partition_max_abs, cross_difference
            )
            if not torch.allclose(first[name], second[name], rtol=0.0, atol=atol):
                raise RuntimeError(
                    f"V2 candidate scorer is stochastic in training mode for {key}"
                )
        slate_scores = torch.stack(
            [first[f"{key}_logps"] for key in keys], dim=1
        )
        response_mask = self._validated_response_mask(batch, keys)
        _, log_mass = exact_slate_mass_loss(slate_scores, mask=response_mask)
        actual_sizes = response_mask.sum(1)
        return {
            "same_partition_repeat_max_abs": repeated_max_abs,
            "cross_partition_diagnostic_max_abs": cross_partition_max_abs,
            "full_slate_log_mass_max": float(log_mass.max().item()),
            "full_slate_log_mass_min": float(log_mass.min().item()),
            "absolute_repeat_tolerance": float(atol),
            "probe_responses": float(len(keys)),
            "probe_actual_slate_size_min": float(actual_sizes.min().item()),
            "probe_actual_slate_size_max": float(actual_sizes.max().item()),
        }

    def _accumulate_dual_mass(self, per_example_mass_loss: torch.Tensor) -> None:
        # Accumulate locally across gradient micro-batches.  One all-reduce at
        # step end preserves DDP no_sync efficiency and weights uneven tails by
        # their true number of examples.
        self._dual_pending_sum += float(
            per_example_mass_loss.detach().float().sum().item()
        )
        self._dual_pending_count += float(per_example_mass_loss.numel())

    def _finalize_dual_optimizer_step(self) -> None:
        if self.slate_mass_mode != "dual":
            return
        if self._dual_pending_count <= 0:
            raise RuntimeError("Dual optimizer step had no accumulated mass observations")
        local = torch.tensor(
            [self._dual_pending_sum, self._dual_pending_count],
            dtype=torch.float64,
            device=self.accelerator.device,
        )
        global_values = self.accelerator.reduce(local, reduction="sum")
        global_count = float(global_values[1].item())
        if global_count <= 0:
            raise RuntimeError("Dual optimizer step reduced to an empty global batch")
        observed = float(global_values[0].item()) / global_count
        previous = self._dual_value
        self._dual_value = projected_dual_update(
            previous,
            observed,
            self.slate_mass_budget,
            self.slate_mass_dual_lr,
            self.slate_mass_dual_max,
        )
        self._dual_updates += 1
        if self._dual_value >= self.slate_mass_dual_max:
            self._dual_at_cap_updates += 1
        self._dual_last_global_mass_loss = observed
        self._dual_last_violation = observed - self.slate_mass_budget
        self._dual_pending_sum = 0.0
        self._dual_pending_count = 0.0
        if self.accelerator.is_main_process:
            self._store(
                {
                    "slate/dual_previous": previous,
                    "slate/dual_weight": self._dual_value,
                    "slate/dual_global_mass_loss": observed,
                    "slate/dual_constraint_violation": self._dual_last_violation,
                    "slate/dual_at_cap": float(
                        self._dual_value >= self.slate_mass_dual_max
                    ),
                },
                "train",
            )

    def _discard_skipped_primal_step(self) -> None:
        self._dual_pending_sum = 0.0
        self._dual_pending_count = 0.0
        self._dual_skipped_primal_steps += 1
        if self.accelerator.is_main_process:
            self._store({"slate/dual_skipped_primal_step": 1.0}, "train")

    def _finish_primal_step(self, global_step: int) -> None:
        if global_step <= self._v2_last_finished_step:
            raise RuntimeError(
                f"V2 optimizer callback repeated/out of order: {global_step} <= "
                f"{self._v2_last_finished_step}"
            )
        skipped = bool(
            getattr(self.accelerator, "optimizer_step_was_skipped", False)
        )
        if self.slate_mass_mode == "dual":
            if skipped:
                self._discard_skipped_primal_step()
            else:
                self._finalize_dual_optimizer_step()
        self._v2_last_finished_step = int(global_step)

    def _validate_loaded_v2_step(self, trainer_global_step: int) -> None:
        if self._v2_loaded_checkpoint_step is None:
            if trainer_global_step != 0:
                raise RuntimeError(
                    "Trainer resumed without loading the matching v2 checkpoint state"
                )
            self._v2_last_finished_step = 0
            return
        if int(self._v2_loaded_checkpoint_step) != int(trainer_global_step):
            raise RuntimeError(
                "V2 state/HF Trainer checkpoint step mismatch: "
                f"{self._v2_loaded_checkpoint_step} != {trainer_global_step}"
            )
        self._v2_last_finished_step = int(trainer_global_step)

    def get_batch_metrics(
        self,
        model,
        batch: Dict[str, Any],
        train_eval: Literal["train", "eval"],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ranking_keys = self._response_keys(batch, self.rank_neg_num)
        preference_keys = ranking_keys[: self.preference_neg_num + 1]
        response_mask = self._validated_response_mask(batch, ranking_keys)
        policy = self._sequence_forward(model, batch, ranking_keys)
        reference = self._reference_forward_v2(batch, preference_keys)

        chosen_ratio = policy["chosen_logps"] - reference["chosen_logps"]
        rejected_ratios = torch.stack(
            [
                policy[f"{key}_logps"] - reference[f"{key}_logps"]
                for key in preference_keys[1:]
            ],
            dim=1,
        )
        preference = sdpo_loss(chosen_ratio, rejected_ratios, self.beta).mean()
        chosen_token_nll = -(
            policy["chosen_logps"] / policy["chosen_counts"]
        ).mean()
        chosen_sequence_nll = -policy["chosen_logps"].mean()
        floor = F.relu(self.floor_margin - chosen_ratio).pow(2).mean()

        slate_scores = torch.stack(
            [policy[f"{key}_logps"] for key in ranking_keys], dim=1
        )
        rank_per_example = policy_listwise_loss(
            slate_scores, self.rank_temperature, mask=response_mask
        )
        rank_objective = rank_per_example.mean()
        masked_scores = slate_scores.float().masked_fill(
            ~response_mask, float("-inf")
        )
        raw_log_mass = torch.logsumexp(masked_scores, dim=1)
        mass_per_example, log_mass = exact_slate_mass_loss(
            slate_scores, mask=response_mask
        )
        mass_objective = mass_per_example.mean()
        slate_mass = log_mass.exp()
        slate_risk = -torch.expm1(log_mass)
        conditional = torch.softmax(masked_scores, dim=1)
        conditional_entropy = -(
            conditional * torch.log(conditional.clamp_min(torch.finfo(torch.float32).tiny))
        ).sum(1)
        ranks = pessimistic_positive_rank(
            slate_scores.detach(), mask=response_mask
        ).float()
        negative_mask = response_mask[:, 1:]
        masked_negative_scores = slate_scores[:, 1:].masked_fill(
            ~negative_mask, float("-inf")
        )
        raw_margin_hardest = (
            slate_scores[:, 0] - masked_negative_scores.max(dim=1).values
        )
        negative_count = negative_mask.sum(1)
        raw_margin_mean = slate_scores[:, 0] - (
            (slate_scores[:, 1:] * negative_mask).sum(1) / negative_count
        )
        actual_slate_size = response_mask.sum(1).float()

        zero = policy["chosen_logps"].sum() * 0.0
        support = zero
        support_metrics = {
            "support/loss": 0.0,
            "support/mass": 1.0,
            "support/hazard": 0.0,
            "support/num_sequences": 0.0,
            "support/num_prefixes": 0.0,
        }
        trajectory_metrics: Dict[str, float] = {}
        if train_eval == "eval" or self.support_source != "none":
            if train_eval == "train" and self.support_source == "on_policy":
                continuations, trajectory_metrics = self._sample(model, batch)
            else:
                continuations = self._chosen_continuations(batch)
            sequences, selection_metrics = self._support_sequences(batch, continuations)
            support, forward_metrics = self._support_forward(
                model, sequences, batch["chosen_input_ids"].shape[0], zero
            )
            support_metrics.update(selection_metrics)
            support_metrics.update(forward_metrics)

        support_weight = self._support_weight() if train_eval == "train" else 0.0
        rank_term = self.lambda_rank * rank_objective
        if self.slate_mass_mode == "fixed":
            mass_term = self.lambda_slate_mass * mass_objective
        elif self.slate_mass_mode == "dual":
            # Include the constant so logs are the true Lagrangian.  The dual is
            # a detached Python scalar and is never minimized by AdamW.
            mass_term = self._dual_value * (
                mass_objective - self.slate_mass_budget
            )
        else:
            mass_term = zero
        optimization_total = (
            preference
            + self.lambda_nll * chosen_token_nll
            + self.lambda_sequence_nll * chosen_sequence_nll
            + self.lambda_floor * floor
            + support_weight * support
            + rank_term
            + mass_term
        )
        total = preference if train_eval == "eval" else optimization_total

        if train_eval == "train" and self.slate_mass_mode == "dual":
            self._accumulate_dual_mass(mass_per_example)

        chosen_reward = self.beta * chosen_ratio.detach()
        rejected_reward = self.beta * rejected_ratios.detach()
        margins = chosen_reward.unsqueeze(1) - rejected_reward
        prefix = "eval_" if train_eval == "eval" else ""
        metrics = {
            f"{prefix}loss/preference": float(preference.detach().item()),
            f"{prefix}loss/chosen_token_nll": float(chosen_token_nll.detach().item()),
            f"{prefix}loss/chosen_sequence_nll": float(
                chosen_sequence_nll.detach().item()
            ),
            f"{prefix}loss/floor": float(floor.detach().item()),
            f"{prefix}loss/rank_lpr": float(rank_objective.detach().item()),
            f"{prefix}loss/exact_slate_mass": float(mass_objective.detach().item()),
            f"{prefix}loss/optimization_total": float(
                optimization_total.detach().item()
            ),
            f"{prefix}loss/returned": float(total.detach().item()),
            f"{prefix}support/current_weight": float(support_weight),
            f"{prefix}rank/current_weight": float(self.lambda_rank),
            f"{prefix}slate/current_weight": float(
                self._dual_value
                if self.slate_mass_mode == "dual"
                else self.lambda_slate_mass
            ),
            f"{prefix}slate/log_mass": float(log_mass.detach().mean().item()),
            f"{prefix}slate/raw_log_mass_max": float(
                raw_log_mass.detach().max().item()
            ),
            f"{prefix}slate/positive_roundoff_rate": float(
                (
                    (raw_log_mass.detach() > 0)
                    & (raw_log_mass.detach() <= MASS_LOG_TOLERANCE)
                ).float().mean().item()
            ),
            f"{prefix}slate/mass_overflow_count": 0.0,
            f"{prefix}slate/exact_mass": float(slate_mass.detach().mean().item()),
            f"{prefix}slate/exact_risk": float(slate_risk.detach().mean().item()),
            f"{prefix}slate/risk_jensen_bound": float(
                (-torch.expm1(-mass_objective.detach())).item()
            ),
            f"{prefix}slate/constraint_violation": float(
                mass_objective.detach().item() - self.slate_mass_budget
            ),
            f"{prefix}slate/actual_size_mean": float(
                actual_slate_size.mean().item()
            ),
            f"{prefix}slate/actual_size_min": float(
                actual_slate_size.min().item()
            ),
            f"{prefix}slate/actual_size_max": float(
                actual_slate_size.max().item()
            ),
            f"{prefix}rank/pessimistic_positive_rank": float(ranks.mean().item()),
            f"{prefix}rank/pessimistic_hr_at_1": float((ranks <= 1).float().mean().item()),
            f"{prefix}rank/pessimistic_hr_at_3": float((ranks <= 3).float().mean().item()),
            f"{prefix}rank/pessimistic_hr_at_5": float((ranks <= 5).float().mean().item()),
            f"{prefix}rank/pessimistic_hr_at_10": float((ranks <= 10).float().mean().item()),
            f"{prefix}rank/pessimistic_mrr": float((1.0 / ranks).mean().item()),
            f"{prefix}rank/pessimistic_ndcg_at_10": float(
                torch.where(
                    ranks <= 10,
                    1.0 / torch.log2(ranks + 1.0),
                    torch.zeros_like(ranks),
                ).mean().item()
            ),
            f"{prefix}rank/conditional_positive_probability": float(
                conditional[:, 0].detach().mean().item()
            ),
            f"{prefix}rank/conditional_entropy": float(
                conditional_entropy.detach().mean().item()
            ),
            f"{prefix}rank/raw_margin_hardest": float(
                raw_margin_hardest.detach().mean().item()
            ),
            f"{prefix}rank/raw_margin_mean": float(
                raw_margin_mean.detach().mean().item()
            ),
            f"{prefix}rewards/chosen": float(chosen_reward.mean().item()),
            f"{prefix}rewards/rejected_mean": float(rejected_reward.mean().item()),
            f"{prefix}rewards/min_margin": float(margins.min(1).values.mean().item()),
            f"{prefix}rewards/accuracy_all": float(
                (margins > 0).all(1).float().mean().item()
            ),
            f"{prefix}logps/chosen": float(
                policy["chosen_logps"].detach().mean().item()
            ),
            f"{prefix}displacement/chosen_ratio": float(
                chosen_ratio.detach().mean().item()
            ),
        }
        for key, value in {**support_metrics, **trajectory_metrics}.items():
            metrics[f"{prefix}{key}"] = float(value)
        if int(getattr(self.accelerator, "num_processes", 1)) > 1:
            # Training curves are paper diagnostics, so do not silently log
            # only rank 0's data shard.  DistributedSampler pads each shard to
            # the same batch size; one mean reduction is therefore exact for
            # these per-batch means (count-like diagnostics become mean/rank).
            names = list(metrics)
            values = torch.tensor(
                [metrics[name] for name in names],
                dtype=torch.float32,
                device=self.accelerator.device,
            )
            reduced = self.accelerator.reduce(values, reduction="sum")
            process_count = float(self.accelerator.num_processes)
            metrics = {
                name: float(value)
                if name.endswith(("support/num_sequences", "support/num_prefixes"))
                else float(value) / process_count
                for name, value in zip(names, reduced.detach().cpu().tolist())
            }
        return total, metrics

    def v2_state_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "slate_mass_mode": self.slate_mass_mode,
            "slate_mass_budget": self.slate_mass_budget,
            "slate_mass_dual_lr": self.slate_mass_dual_lr,
            "slate_mass_dual_max": self.slate_mass_dual_max,
            "dual_value": self._dual_value,
            "dual_updates": self._dual_updates,
            "dual_at_cap_updates": self._dual_at_cap_updates,
            "dual_skipped_primal_steps": self._dual_skipped_primal_steps,
            "dual_pending_sum": self._dual_pending_sum,
            "dual_pending_count": self._dual_pending_count,
            "dual_last_global_mass_loss": self._dual_last_global_mass_loss,
            "dual_last_violation": self._dual_last_violation,
            "trainer_global_step": int(self.state.global_step),
        }

    def save_v2_state(self, directory: str | Path) -> None:
        if not self.is_world_process_zero():
            return
        target_dir = Path(directory).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / self.V2_STATE_NAME
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.v2_state_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)

    def load_v2_state(self, directory: str | Path) -> None:
        path = Path(directory).expanduser().resolve() / self.V2_STATE_NAME
        if not path.is_file():
            if self.slate_mass_mode == "dual":
                raise FileNotFoundError(
                    f"Dual-mode resume requires {path}; refusing to reset the multiplier"
                )
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "slate_mass_mode": self.slate_mass_mode,
            "slate_mass_budget": self.slate_mass_budget,
            "slate_mass_dual_lr": self.slate_mass_dual_lr,
            "slate_mass_dual_max": self.slate_mass_dual_max,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"V2 resume state mismatch for {key}: {payload.get(key)!r} != {value!r}")
        self._dual_value = float(payload["dual_value"])
        self._dual_updates = int(payload["dual_updates"])
        self._dual_at_cap_updates = int(payload["dual_at_cap_updates"])
        self._dual_skipped_primal_steps = int(
            payload.get("dual_skipped_primal_steps", 0)
        )
        self._dual_pending_sum = float(payload.get("dual_pending_sum", 0.0))
        self._dual_pending_count = float(payload.get("dual_pending_count", 0.0))
        self._dual_last_global_mass_loss = float(
            payload.get("dual_last_global_mass_loss", 0.0)
        )
        self._dual_last_violation = float(payload.get("dual_last_violation", 0.0))
        if self._dual_pending_count != 0:
            raise ValueError("Checkpoint contains a partial gradient-accumulation dual state")
        recorded_step = int(payload.get("trainer_global_step", -1))
        trainer_state_path = path.parent / "trainer_state.json"
        if not trainer_state_path.is_file():
            raise FileNotFoundError(
                f"V2 resume requires the matching HF state: {trainer_state_path}"
            )
        trainer_payload = json.loads(trainer_state_path.read_text(encoding="utf-8"))
        hf_step = int(trainer_payload.get("global_step", -2))
        if recorded_step < 0 or recorded_step != hf_step:
            raise ValueError(
                f"V2/HF checkpoint step mismatch in {path.parent}: "
                f"{recorded_step} != {hf_step}"
            )
        self._v2_loaded_checkpoint_step = recorded_step


__all__ = ["DehallucinationSDPOV2Trainer"]
