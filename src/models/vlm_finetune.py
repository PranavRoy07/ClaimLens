"""Phase 2: QLoRA / LoRA Fine-Tuning Script for Qwen2.5-VL-3B-Instruct on Medical Claims.
Ready to run on Google Colab (T4/L4), Kaggle, or Modal GPU with Hugging Face PEFT + TRL + MLflow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "You are ClaimLens, a medical insurance Document-AI extractor. "
    "Extract patient_name, hospital_name, policy_number, admission_date, discharge_date, "
    "diagnosis_code (ICD-10), line_items, subtotal, tax_amount, and total_amount as strict JSON."
)


def build_instruction_dataset(claims_json_path: Path) -> list[dict]:
    records = json.loads(claims_json_path.read_text(encoding="utf-8"))
    samples = []
    for rec in records:
        claim = rec["claim"]
        samples.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Extract structured claim JSON for document {rec['claim_id']} ({claim['hospital_name']})."},
                {"role": "assistant", "content": json.dumps(claim, ensure_ascii=False)},
            ]
        })
    return samples


def train_lora(
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    train_path: str = "data/train_claims.json",
    output_dir: str = "artifacts/claimlens-qwen2.5-vl-3b-lora",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lr: float = 2e-4,
    epochs: int = 3,
) -> None:
    """Execute 4-bit QLoRA fine-tuning when GPU + HF stack are available."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForVision2Seq.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    rows = build_instruction_dataset(Path(train_path))
    ds = Dataset.from_list(rows)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=lr,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=processor)
    trainer.train()
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClaimLens QLoRA Fine-Tuning")
    parser.add_argument("--dry-run", action="store_true", help="Export formatted instruction dataset without GPU")
    parser.add_argument("--train-path", default="data/train_claims.json")
    args = parser.parse_args()

    if args.dry_run:
        samples = build_instruction_dataset(Path(args.train_path))
        out = Path("data/vlm_instruction_train.jsonl")
        out.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8")
        print(f"Prepared {len(samples)} VLM instruction samples -> {out}")
    else:
        train_lora(train_path=args.train_path)
