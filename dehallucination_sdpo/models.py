"""Consistent tokenizer, quantization, LoRA, policy, and reference loading."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must provide EOS when PAD is undefined")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def model_kwargs(load_in_4bit: bool) -> Dict[str, Any]:
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    kwargs: Dict[str, Any] = {"trust_remote_code": True}
    if use_cuda:
        kwargs["device_map"] = {"": torch.cuda.current_device()}
        kwargs["torch_dtype"] = torch.bfloat16 if use_bf16 else torch.float16
    if load_in_4bit and use_cuda:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=False,
        )
    return kwargs


def load_base(model_name: str, load_in_4bit: bool):
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs(load_in_4bit),
    )


def load_policy_and_reference(
    model_name: str,
    sft_adapter: str,
    load_in_4bit: bool,
    gradient_checkpointing: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
) -> Tuple[Any, Any]:
    """Initialize trainable policy and frozen reference from the same SFT state."""
    policy_base = load_base(model_name, load_in_4bit)
    policy_base.config.use_cache = False
    if load_in_4bit and torch.cuda.is_available():
        policy_base = prepare_model_for_kbit_training(
            policy_base,
            use_gradient_checkpointing=gradient_checkpointing,
        )
    if sft_adapter:
        policy = PeftModel.from_pretrained(policy_base, sft_adapter, is_trainable=True)
    else:
        policy = get_peft_model(
            policy_base,
            LoraConfig(
                inference_mode=False,
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=LORA_TARGETS,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )

    reference_base = load_base(model_name, load_in_4bit)
    reference_base.config.use_cache = False
    reference = (
        PeftModel.from_pretrained(reference_base, sft_adapter, is_trainable=False)
        if sft_adapter
        else reference_base
    )
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    return policy, reference


def load_inference_model(
    model_name: str,
    adapter_path: str,
    load_in_4bit: bool,
):
    model = load_base(model_name, load_in_4bit)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    return model

