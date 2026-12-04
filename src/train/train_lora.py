import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import AutoPeftModelForCausalLM, LoraConfig, PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, PreTrainedModel, set_seed
from trl import SFTConfig, SFTTrainer


def train_lora(
    train_dataset: Dataset,
    seed: int,
    data_seed: int,
    output_dir: Path,
    model_id: str,
    quantize: bool,
) -> PreTrainedModel:
    # SFTTrainer attaches the LoRA weights before Trainer seeds itself, so seed here for a reproducible init
    set_seed(seed)

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.pad_token = "<|finetune_right_pad_id|>"  # never eos: the collator would mask <|eot_id|> out of the loss
    tok.padding_side = "right"  # what does it mean?

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if quantize
        else None
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",  # ?
        task_type="CAUSAL_LM",  # ?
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
    batch_size = 1
    gradient_accumulation_steps = 16
    effective_batch_size = batch_size * gradient_accumulation_steps
    max_steps = math.ceil(len(train_dataset) / effective_batch_size) * num_train_epochs

    args = SFTConfig(
        output_dir=str(output_dir),
        model_init_kwargs={"dtype": torch.bfloat16},
        max_length=1536,
        packing=False,
        assistant_only_loss=True,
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
        quantization_config=quant,
        peft_config=peft_config,
    )
    has_checkpoint = any(output_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=has_checkpoint)
    return trainer.model


def save_lora(model: PeftModel, output_dir: Path) -> None:
    model.save_pretrained(output_dir)


def load_lora(adapter_dir: Path) -> PeftModel:
    # the base model id is read from the adapter_config.json written by save_lora
    return AutoPeftModelForCausalLM.from_pretrained(adapter_dir, dtype=torch.bfloat16)
