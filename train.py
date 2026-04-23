"""Fine-tune MiniLM (~33M params) for English NLI on SNLI + MNLI.

Designed to run on a single Google Colab T4/L4 GPU (~15 GB VRAM).
After training, the model and tokenizer are saved to ./MODEL so that
test.py (the grading-compatible script) can load them with:

    AutoTokenizer.from_pretrained("./MODEL")
    NLI.from_pretrained("./MODEL")
"""

import os
import numpy as np
import torch

from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

import evaluate

from model import NLI, collate_fn, tokenizes, DEFAULT_ENCODER, MAX_LENGTH


OUTPUT_DIR = "./NLIMODEL"      # Trainer checkpoints (large, can be deleted)
MODEL_DIR = "./MODEL"          # Final model + tokenizer to submit
ENCODER_NAME = DEFAULT_ENCODER  # microsoft/MiniLM-L12-H384-uncased

# Colab-friendly knobs (override by env vars without editing code):
#   TRAIN_BATCH_SIZE=96 GRAD_ACCUM=1 EVAL_BATCH_SIZE=256 python train.py
TRAIN_BATCH_SIZE = int(os.getenv("TRAIN_BATCH_SIZE", "96"))
EVAL_BATCH_SIZE = int(os.getenv("EVAL_BATCH_SIZE", "256"))
GRAD_ACCUM = int(os.getenv("GRAD_ACCUM", "1"))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", "6"))

# ---------------------------------------------------------------------------
# 1. Tokenizer: reuse the pretrained MiniLM tokenizer and persist it to MODEL/
# ---------------------------------------------------------------------------
hf_tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
os.makedirs(MODEL_DIR, exist_ok=True)
hf_tokenizer.save_pretrained(MODEL_DIR)


# ---------------------------------------------------------------------------
# 2. Datasets: SNLI + MNLI, drop -1 (no-consensus) labels
# ---------------------------------------------------------------------------
snli = load_dataset("stanfordnlp/snli")
mnli = load_dataset("nyu-mll/multi_nli")

snli_train = snli["train"].filter(lambda x: x["label"] != -1)
mnli_train = mnli["train"].filter(lambda x: x["label"] != -1)

# Both datasets already share the columns: premise, hypothesis, label
# with the same label scheme: 0=entailment, 1=neutral, 2=contradiction.
keep_cols = ["premise", "hypothesis", "label"]
snli_train = snli_train.remove_columns(
    [c for c in snli_train.column_names if c not in keep_cols]
)
mnli_train = mnli_train.remove_columns(
    [c for c in mnli_train.column_names if c not in keep_cols]
)

train_raw = concatenate_datasets([snli_train, mnli_train]).shuffle(seed=42)

val_raw = mnli["validation_matched"].filter(lambda x: x["label"] != -1)
val_raw = val_raw.remove_columns(
    [c for c in val_raw.column_names if c not in keep_cols]
)


# ---------------------------------------------------------------------------
# 3. Encode using the same `tokenizes` helper that test.py will call.
# ---------------------------------------------------------------------------
def encode(example):
    text = f"{example['premise']} [CLS] {example['hypothesis']}"
    enc = tokenizes(text, hf_tokenizer)
    return {"input_ids": enc["input_ids"], "labels": example["label"]}


train_set = train_raw.map(
    encode, remove_columns=train_raw.column_names, num_proc=2
)
val_set = val_raw.map(
    encode, remove_columns=val_raw.column_names, num_proc=2
)


# ---------------------------------------------------------------------------
# 4. Model: MiniLM encoder + classification head over the [CLS] token
# ---------------------------------------------------------------------------
model = NLI.from_encoder(encoder_name=ENCODER_NAME, nclass=3)

allparams = sum(p.numel() for p in model.parameters())
trainparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"All Param: {allparams:,} | Train Param: {trainparams:,}")
assert allparams <= 40_000_000, "Model exceeds the 40M parameter budget!"
print(
    f"Train settings => batch={TRAIN_BATCH_SIZE}, eval_batch={EVAL_BATCH_SIZE}, "
    f"grad_accum={GRAD_ACCUM}, epochs={NUM_EPOCHS}"
)
print(f"Model name: {ENCODER_NAME}")
print(f"Max length: {MAX_LENGTH}")
print(f"Train samples: {len(train_set):,} | Val samples: {len(val_set):,}")


# ---------------------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------------------
acc_metric = evaluate.load("accuracy")
prec_metric = evaluate.load("precision")
rec_metric = evaluate.load("recall")
f1_metric = evaluate.load("f1")


def compute_metrics(results):
    pred, targ = results
    pred = np.argmax(pred, axis=-1)
    return {
        "accuracy": acc_metric.compute(predictions=pred, references=targ)["accuracy"],
        "precision": prec_metric.compute(
            predictions=pred, references=targ, average="macro", zero_division=0
        )["precision"],
        "recall": rec_metric.compute(
            predictions=pred, references=targ, average="macro", zero_division=0
        )["recall"],
        "f1": f1_metric.compute(
            predictions=pred, references=targ, average="macro"
        )["f1"],
    }


# ---------------------------------------------------------------------------
# 6. Trainer: tuned for a single Colab T4 (~15 GB VRAM)
# ---------------------------------------------------------------------------
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.06,
    gradient_accumulation_steps=GRAD_ACCUM,
    fp16=torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="epoch",
    save_safetensors=True,
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_accuracy",
    greater_is_better=True,
    logging_steps=200,
    dataloader_pin_memory=True,
    dataloader_num_workers=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_set,
    eval_dataset=val_set,
    data_collator=collate_fn,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("==== Final TrainingArguments ====")
print(f"learning_rate={args.learning_rate}")
print(f"weight_decay={args.weight_decay}")
print(f"warmup_ratio={args.warmup_ratio}")
print(f"num_train_epochs={args.num_train_epochs}")
print(f"per_device_train_batch_size={args.per_device_train_batch_size}")
print(f"per_device_eval_batch_size={args.per_device_eval_batch_size}")
print(f"gradient_accumulation_steps={args.gradient_accumulation_steps}")
print(f"fp16={args.fp16}")
print("================================")

trainer.train()
trainer.save_model(MODEL_DIR)  # saves config.json + model weights
hf_tokenizer.save_pretrained(MODEL_DIR)  # re-save in case it was overwritten

print("Saved model + tokenizer to", MODEL_DIR)
