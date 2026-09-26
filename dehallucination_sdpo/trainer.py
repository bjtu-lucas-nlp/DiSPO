"""Unified S-DPO, NLL/floor baselines, and trie-support trainer."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import inspect
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer, TrainingArguments

from .losses import sdpo_loss, support_loss
from .trie import CatalogTrie, PrefixState, select_states


def pad_right(tensor: torch.Tensor, length: int, value: int) -> torch.Tensor:
    if tensor.shape[1] >= length:
        return tensor
    padding = torch.full(
        (tensor.shape[0], length - tensor.shape[1]),
        value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, padding], dim=1)


def rejected_sort_key(key: str) -> int:
    return int(key[len("rejected"):] or 0)


@dataclass(frozen=True)
class SupportSequence:
    input_ids: Tuple[int, ...]
    selected_positions: Tuple[int, ...]
    allowed_token_ids: Tuple[Tuple[int, ...], ...]
    example_index: int


class DehallucinationSDPOTrainer(Trainer):
    """One harness for all soft-training comparisons.

    ``support_source=none, lambda_nll=lambda_floor=0`` is the controlled S-DPO
    baseline.  Evaluation loss is always the S-DPO validation loss, so model
    selection does not use a method-specific stochastic objective.
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        tokenizer,
        trie: CatalogTrie,
        args: TrainingArguments,
        data_collator,
        train_dataset=None,
        eval_dataset=None,
        *,
        beta: float = 0.1,
        lambda_nll: float = 0.0,
        lambda_floor: float = 0.0,
        floor_margin: float = 0.0,
        lambda_support: float = 0.0,
        support_source: str = "none",
        support_prefix_mode: str = "all_alive",
        support_ooc_only: bool = False,
        support_reduction: str = "trajectory_sum",
        max_support_prefixes: int = 0,
        support_warmup_steps: int = 0,
        sample_max_new_tokens: int = 64,
        sample_temperature: float = 1.0,
        sample_top_p: float = 0.9,
        sample_top_k: int | None = None,
        sample_do_sample: bool = True,
        support_seed: int = 1958,
        preference_micro_batch_size: int = 4,
        cache_reference_logps: bool = True,
        callbacks=None,
        optimizers=(None, None),
    ) -> None:
        if support_source not in {"none", "chosen_static", "on_policy"}:
            raise ValueError("support_source must be none, chosen_static, or on_policy")
        if support_prefix_mode not in {"all_alive", "first_exit"}:
            raise ValueError("Invalid support_prefix_mode")
        if support_reduction not in {"trajectory_sum", "prefix_mean"}:
            raise ValueError("Invalid support_reduction")
        if lambda_support > 0 and support_source == "none":
            raise ValueError("lambda_support > 0 requires a support source")
        if lambda_support == 0 and support_source != "none":
            raise ValueError("Non-none support source requires lambda_support > 0")
        if max_support_prefixes < 0:
            raise ValueError("max_support_prefixes must be >= 0; 0 means all")
        if sample_top_k is not None and (
            isinstance(sample_top_k, bool)
            or not isinstance(sample_top_k, int)
            or sample_top_k < 0
        ):
            raise ValueError("sample_top_k must be a non-negative integer or None")
        if ref_model is None:
            raise ValueError("ref_model is required")

        self.ref_model = ref_model
        self.catalog_tokenizer = tokenizer
        self.trie = trie
        self.beta = float(beta)
        self.lambda_nll = float(lambda_nll)
        self.lambda_floor = float(lambda_floor)
        self.floor_margin = float(floor_margin)
        self.lambda_support = float(lambda_support)
        self.support_source = support_source
        self.support_prefix_mode = support_prefix_mode
        self.support_ooc_only = bool(support_ooc_only)
        self.support_reduction = support_reduction
        self.max_support_prefixes = int(max_support_prefixes)
        self.support_warmup_steps = int(support_warmup_steps)
        self.sample_max_new_tokens = int(sample_max_new_tokens)
        self.sample_temperature = float(sample_temperature)
        self.sample_top_p = float(sample_top_p)
        self.sample_top_k = sample_top_k
        self.sample_do_sample = bool(sample_do_sample)
        self.support_seed = int(support_seed)
        self.preference_micro_batch_size = int(preference_micro_batch_size)
        self.cache_reference_logps = bool(cache_reference_logps)
        if self.preference_micro_batch_size <= 0:
            raise ValueError("preference_micro_batch_size must be positive")
        self._reference_cache: Dict[Tuple[str, str], float] = {}
        self.label_pad_token_id = -100
        self.padding_value = int(tokenizer.pad_token_id)
        self._stored_metrics = defaultdict(lambda: defaultdict(list))
        args.remove_unused_columns = False

        kwargs = dict(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=callbacks,
            optimizers=optimizers,
            compute_metrics=None,
        )
        signature = inspect.signature(Trainer.__init__).parameters
        kwargs["processing_class" if "processing_class" in signature else "tokenizer"] = tokenizer
        super().__init__(**kwargs)

        for parameter in self.ref_model.parameters():
            parameter.requires_grad_(False)
        self.ref_model.eval()
        self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

    def _rejected_keys(self, batch: Dict[str, Any]) -> List[str]:
        keys = [
            key[:-len("_input_ids")]
            for key in batch
            if key.startswith("rejected") and key.endswith("_input_ids")
        ]
        return sorted(keys, key=rejected_sort_key)

    def _preference_forward(self, model: nn.Module, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        response_keys = ["chosen"] + self._rejected_keys(batch)
        max_length = max(batch[f"{key}_input_ids"].shape[1] for key in response_keys)
        input_parts, attention_parts, label_parts = [], [], []
        slices: Dict[str, slice] = {}
        start = 0
        for key in response_keys:
            size = batch[f"{key}_input_ids"].shape[0]
            input_parts.append(pad_right(batch[f"{key}_input_ids"], max_length, self.padding_value))
            attention_parts.append(pad_right(batch[f"{key}_attention_mask"], max_length, 0))
            label_parts.append(pad_right(batch[f"{key}_labels"], max_length, self.label_pad_token_id))
            slices[key] = slice(start, start + size)
            start += size
        input_ids = torch.cat(input_parts, 0)
        attention = torch.cat(attention_parts, 0)
        labels = torch.cat(label_parts, 0)
        summed_parts, count_parts = [], []
        for offset in range(0, input_ids.shape[0], self.preference_micro_batch_size):
            stop = offset + self.preference_micro_batch_size
            chunk_labels = labels[offset:stop, 1:]
            mask = chunk_labels != self.label_pad_token_id
            counts = mask.sum(-1).clamp(min=1)
            raw_logits = model(
                input_ids=input_ids[offset:stop],
                attention_mask=attention[offset:stop],
            ).logits[:, :-1]
            # Full-sequence logits remain in the model dtype.  Only response
            # positions enter FP32 logsumexp, preventing K=10 from exploding
            # memory while preserving stable sequence log-probabilities.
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
        summed = torch.cat(summed_parts)
        counts = torch.cat(count_parts)
        result: Dict[str, torch.Tensor] = {}
        for key in response_keys:
            result[f"{key}_logps"] = summed[slices[key]]
            result[f"{key}_counts"] = counts[slices[key]].float()
        return result

    def _reference_forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        response_keys = ["chosen"] + self._rejected_keys(batch)
        ids = [str(value) for value in batch["id"]]
        complete = self.cache_reference_logps and all(
            (example_id, key) in self._reference_cache
            for example_id in ids for key in response_keys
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
            result = self._preference_forward(self.ref_model, batch)
        if self.cache_reference_logps:
            for key in response_keys:
                values = result[f"{key}_logps"].detach().float().cpu().tolist()
                for example_id, value in zip(ids, values):
                    self._reference_cache[(example_id, key)] = float(value)
        return result

    def _trim_generation(self, ids: Sequence[int]) -> List[int]:
        """Keep every sampled token through the first EOS, including real PADs.

        Only tokens after EOS are generation padding.  With distinct PAD/EOS
        IDs, deleting a sampled PAD before EOS would hide a catalog-trie exit.
        A sequence without EOS must therefore retain all of its sampled IDs.
        """
        eos = self.catalog_tokenizer.eos_token_id
        output = []
        for raw in ids:
            token = int(raw)
            output.append(token)
            if eos is not None and token == int(eos):
                break
        return output

    @torch.no_grad()
    def _sample(self, model: nn.Module, batch: Dict[str, Any]) -> Tuple[List[List[int]], Dict[str, float]]:
        unwrapped = self.accelerator.unwrap_model(model)
        was_training = unwrapped.training
        previous_cache = getattr(getattr(unwrapped, "config", None), "use_cache", None)
        unwrapped.eval()
        if previous_cache is not None:
            unwrapped.config.use_cache = True
        # ``global_step`` is shared by every micro-batch accumulated into one
        # optimizer update.  Mix in stable example IDs so those micro-batches
        # do not reuse an identical sampling stream while resumed runs remain
        # exactly reproducible.
        batch_key = "\0".join(str(value) for value in batch["id"])
        batch_offset = int.from_bytes(
            hashlib.sha256(batch_key.encode("utf-8")).digest()[:8], "big"
        )
        seed = (
            self.support_seed
            + 1009 * int(self.state.global_step)
            + 9176 * int(getattr(self.args, "process_index", 0))
            + batch_offset
        ) % (2**63 - 1)
        devices = []
        if batch["prompt_input_ids"].is_cuda:
            devices = [batch["prompt_input_ids"].device.index]
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                generation_kwargs = dict(
                    input_ids=batch["prompt_input_ids"],
                    attention_mask=batch["prompt_attention_mask"],
                    max_new_tokens=self.sample_max_new_tokens,
                    do_sample=self.sample_do_sample,
                    pad_token_id=self.catalog_tokenizer.pad_token_id,
                    eos_token_id=self.catalog_tokenizer.eos_token_id,
                )
                if self.sample_do_sample:
                    generation_kwargs.update(
                        temperature=self.sample_temperature,
                        top_p=self.sample_top_p,
                    )
                    # None preserves the checkpoint's historical default;
                    # an explicit zero disables its top-k cutoff.
                    if self.sample_top_k is not None:
                        generation_kwargs["top_k"] = self.sample_top_k
                generated = unwrapped.generate(**generation_kwargs)
        finally:
            if previous_cache is not None:
                unwrapped.config.use_cache = previous_cache
            if was_training:
                unwrapped.train()
        width = batch["prompt_input_ids"].shape[1]
        continuations = [self._trim_generation(row.tolist()) for row in generated[:, width:]]
        traces = [self.trie.trace(ids, self.catalog_tokenizer.eos_token_id) for ids in continuations]
        exits = [trace.exit_position for trace in traces if trace.exited]
        diagnostics = {
            "on_policy/ooc_rate": sum(trace.exited for trace in traces) / max(1, len(traces)),
            "on_policy/complete_rate": sum(trace.completed_item for trace in traces) / max(1, len(traces)),
            "on_policy/mean_exit_position": (
                sum(int(x) for x in exits if x is not None) / len(exits) if exits else 0.0
            ),
        }
        return continuations, diagnostics

    def _chosen_continuations(self, batch: Dict[str, Any]) -> List[List[int]]:
        output = []
        for labels in batch["chosen_labels"]:
            output.append(labels[labels != self.label_pad_token_id].tolist())
        return output

    def _support_sequences(
        self,
        batch: Dict[str, Any],
        continuations: Sequence[Sequence[int]],
    ) -> Tuple[List[SupportSequence], Dict[str, float]]:
        sequences = []
        traces = []
        for example_index, continuation in enumerate(continuations):
            prompt = batch["prompt_input_ids"][example_index][
                batch["prompt_attention_mask"][example_index].bool()
            ].tolist()
            trace = self.trie.trace(continuation, self.catalog_tokenizer.eos_token_id)
            traces.append(trace)
            states = select_states(
                trace,
                self.support_prefix_mode,
                self.max_support_prefixes,
                self.support_ooc_only,
            )
            if not states:
                continue
            max_position = max(state.position for state in states)
            context = tuple(prompt + list(continuation[:max_position]))
            positions = tuple(len(prompt) - 1 + state.position for state in states)
            allowed = tuple(state.allowed_token_ids for state in states)
            sequences.append(SupportSequence(context, positions, allowed, example_index))
        return sequences, {
            "support/num_sequences": float(len(sequences)),
            "support/num_prefixes": float(sum(len(seq.selected_positions) for seq in sequences)),
        }

    def _support_forward(
        self,
        model: nn.Module,
        sequences: Sequence[SupportSequence],
        batch_size: int,
        zero: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not sequences:
            return zero, {"support/loss": 0.0, "support/mass": 1.0, "support/hazard": 0.0}
        max_length = max(len(sequence.input_ids) for sequence in sequences)
        device = zero.device
        input_ids = torch.full(
            (len(sequences), max_length), self.padding_value, dtype=torch.long, device=device
        )
        attention = torch.zeros_like(input_ids)
        for row, sequence in enumerate(sequences):
            length = len(sequence.input_ids)
            input_ids[row, :length] = torch.tensor(sequence.input_ids, device=device)
            attention[row, :length] = 1
        raw_logits = model(input_ids=input_ids, attention_mask=attention).logits
        selected_logits, allowed, example_indices = [], [], []
        for row, sequence in enumerate(sequences):
            for position, token_set in zip(sequence.selected_positions, sequence.allowed_token_ids):
                selected_logits.append(raw_logits[row, position].float())
                allowed.append(token_set)
                example_indices.append(sequence.example_index)
        per_prefix = support_loss(torch.stack(selected_logits), allowed)
        if self.support_reduction == "prefix_mean":
            value = per_prefix.mean()
        else:
            per_example = torch.zeros(batch_size, dtype=per_prefix.dtype, device=device)
            indices = torch.tensor(example_indices, dtype=torch.long, device=device)
            per_example.scatter_add_(0, indices, per_prefix)
            value = per_example.mean()
        mass = torch.exp(-per_prefix.detach())
        return value, {
            "support/loss": float(value.detach().item()),
            "support/mass": float(mass.mean().item()),
            "support/hazard": float((1 - mass).mean().item()),
        }

    def _support_weight(self) -> float:
        if self.support_warmup_steps <= 0:
            return self.lambda_support
        scale = min(1.0, (int(self.state.global_step) + 1) / self.support_warmup_steps)
        return self.lambda_support * scale

    def get_batch_metrics(
        self,
        model: nn.Module,
        batch: Dict[str, Any],
        train_eval: Literal["train", "eval"],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        policy = self._preference_forward(model, batch)
        reference = self._reference_forward(batch)
        rejected_keys = self._rejected_keys(batch)
        chosen_ratio = policy["chosen_logps"] - reference["chosen_logps"]
        rejected_ratios = torch.stack(
            [policy[f"{key}_logps"] - reference[f"{key}_logps"] for key in rejected_keys], 1
        )
        preference = sdpo_loss(chosen_ratio, rejected_ratios, self.beta).mean()
        chosen_nll = -(policy["chosen_logps"] / policy["chosen_counts"]).mean()
        floor = F.relu(self.floor_margin - chosen_ratio).pow(2).mean()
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
        # Every method receives the same deterministic chosen-prefix support
        # diagnostic at evaluation.  It is never added to eval_loss.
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

        weight = self._support_weight() if train_eval == "train" else 0.0
        total = preference if train_eval == "eval" else (
            preference
            + self.lambda_nll * chosen_nll
            + self.lambda_floor * floor
            + weight * support
        )
        chosen_reward = self.beta * chosen_ratio.detach()
        rejected_reward = self.beta * rejected_ratios.detach()
        margins = chosen_reward.unsqueeze(1) - rejected_reward
        prefix = "eval_" if train_eval == "eval" else ""
        metrics = {
            f"{prefix}loss/preference": float(preference.detach().item()),
            f"{prefix}loss/chosen_nll": float(chosen_nll.detach().item()),
            f"{prefix}loss/floor": float(floor.detach().item()),
            f"{prefix}loss/total": float(total.detach().item()),
            f"{prefix}support/current_weight": float(weight),
            f"{prefix}rewards/chosen": float(chosen_reward.mean().item()),
            f"{prefix}rewards/rejected_mean": float(rejected_reward.mean().item()),
            f"{prefix}rewards/min_margin": float(margins.min(1).values.mean().item()),
            f"{prefix}rewards/accuracy_all": float((margins > 0).all(1).float().mean().item()),
            f"{prefix}logps/chosen": float(policy["chosen_logps"].detach().mean().item()),
            f"{prefix}displacement/chosen_ratio": float(chosen_ratio.detach().mean().item()),
        }
        for key, value in {**support_metrics, **trajectory_metrics}.items():
            metrics[f"{prefix}{key}"] = float(value)
        return total, metrics

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, metrics = self.get_batch_metrics(model, inputs, "train")
        if self.accelerator.is_main_process:
            self._store(metrics, "train")
        return (loss, {"metrics": metrics}) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        with torch.no_grad():
            loss, metrics = self.get_batch_metrics(model, inputs, "eval")
        if self.accelerator.is_main_process:
            self._store(metrics, "eval")
        return loss.detach(), None, None

    def _store(self, metrics: Dict[str, float], split: str) -> None:
        for key, value in metrics.items():
            self._stored_metrics[split][key].append(float(value))

    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        split = "train" if "loss" in logs else "eval"
        for key, values in self._stored_metrics[split].items():
            if values:
                logs[key] = sum(values) / len(values)
        self._stored_metrics[split].clear()
        super().log(logs, *args, **kwargs)


__all__ = ["DehallucinationSDPOTrainer"]
