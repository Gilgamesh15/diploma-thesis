import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import AutoPeftModelForCausalLM, LoraConfig, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

from src.data.base import PAD_TOKEN
from src.utils import device


def train_lora(
    train_dataset: Dataset,
    seed: int,
    data_seed: int,
    output_dir: Path,
    model_id: str,
    quantize: bool,
    batch_size: int,
    gradient_accumulation_steps: int,
) -> PreTrainedModel:
    # the split is set per machine, but the effective batch of 16 is part of the recipe
    if batch_size * gradient_accumulation_steps != 16:
        raise ValueError(
            f"batch_size * gradient_accumulation_steps must be 16, "
            f"got {batch_size} * {gradient_accumulation_steps}"
        )

    # SFTTrainer attaches the LoRA weights before Trainer seeds itself, so seed here for a reproducible init
    set_seed(seed)

    tok = AutoTokenizer.from_pretrained(model_id)
    # never eos: the collator would mask <|eot_id|> out of the loss
    tok.pad_token = PAD_TOKEN
    tok.padding_side = "right"

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    num_train_epochs = 3
    effective_batch_size = batch_size * gradient_accumulation_steps
    max_steps = math.ceil(len(train_dataset) / effective_batch_size) * num_train_epochs

    args = SFTConfig(
        output_dir=str(output_dir),
        model_init_kwargs={"dtype": torch.bfloat16},
        max_length=1536,
        packing=False,
        # rows are prompt/completion, so only the final answer is learned; earlier turns are organic context
        completion_only_loss=True,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,  # a float below 1 is a ratio of total steps (transformers 5 removed warmup_ratio)
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(1, max_steps // 10),
        save_total_limit=2,
        seed=seed,
        data_seed=data_seed,
        report_to="none",
        dataloader_num_workers=2,
    )
    trainer = SFTTrainer(
        model=model_id,
        args=args,
        train_dataset=train_dataset,
        processing_class=tok,
        quantization_config=quantization_config(quantize),
        peft_config=peft_config,
    )
    has_checkpoint = any(output_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=has_checkpoint)
    return trainer.model


def save_lora(model: PeftModel, output_dir: Path) -> None:
    # written aside and renamed, so an existing adapter dir is always a complete one
    partial = output_dir.with_name(output_dir.name + ".tmp")
    model.save_pretrained(partial)
    partial.rename(output_dir)


def quantization_config(quantize: bool) -> BitsAndBytesConfig | None:
    if not quantize:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_base(model_id: str, quantize: bool) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        quantization_config=quantization_config(quantize),
        device_map={"": device()},
    )


def load_lora(adapter_dir: Path, quantize: bool) -> PeftModel:
    # the base model id is read from the adapter_config.json written by save_lora;
    # it must load quantized as in training, or the adapter runs on a different base
    return AutoPeftModelForCausalLM.from_pretrained(
        adapter_dir,
        dtype=torch.bfloat16,
        quantization_config=quantization_config(quantize),
        device_map={"": device()},
    )
