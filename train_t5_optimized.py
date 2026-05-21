import json
import os
from datasets import Dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
import matplotlib.pyplot as plt

print("Loading training data...")
all_data = []

try:
    d = json.load(open("dataset/training_data_combined.json"))
    all_data.extend([x for x in d if x.get("input") and x.get("output")])
    print("training_data_full.json: " + str(len(d)) + " samples")
except Exception as e:
    print("Error loading full data: " + str(e))

try:
    d = json.load(open("dataset/training_data.json"))
    all_data.extend([x for x in d if x.get("input") and x.get("output")])
    print("training_data.json: " + str(len(d)) + " samples")
except Exception as e:
    print("Error: " + str(e))

try:
    d = json.load(open("training_data/finetune_dataset.json"))
    for item in d:
        if item.get("decisions_input") and item.get("decisions_output"):
            all_data.append({"input": item["decisions_input"], "output": item["decisions_output"]})
        if item.get("actions_input") and item.get("actions_output"):
            all_data.append({"input": item["actions_input"], "output": item["actions_output"]})
        if item.get("points_input") and item.get("points_output"):
            all_data.append({"input": item["points_input"], "output": item["points_output"]})
    print("finetune_dataset.json: " + str(len(d)) + " samples")
except Exception as e:
    print("Error: " + str(e))

seen = set()
clean = []
for item in all_data:
    key = str(item.get("input",""))[:100]
    if key not in seen and item.get("input","").strip() and item.get("output","").strip():
        seen.add(key)
        clean.append(item)

print("Total unique samples: " + str(len(clean)))

split = max(1, int(len(clean) * 0.1))
val_data   = clean[:split]
train_data = clean[split:]
print("Train: " + str(len(train_data)) + "  Val: " + str(len(val_data)))

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model     = T5ForConditionalGeneration.from_pretrained("t5-small")

def preprocess(example):
    inp = str(example.get("input", "") or "")[:2000]
    out = str(example.get("output", "") or "")
    if not inp.strip() or not out.strip():
        return {"input_ids": [], "attention_mask": [], "labels": []}
    enc = tokenizer(inp, max_length=512, truncation=True, padding="max_length")
    lbl = tokenizer(text_target=out, max_length=128, truncation=True, padding="max_length")
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lbl["input_ids"]}

train_ds = Dataset.from_list(train_data).map(preprocess, batched=False)
val_ds   = Dataset.from_list(val_data).map(preprocess, batched=False)

training_args = TrainingArguments(
    output_dir                  = "t5_meeting_model_v3",
    num_train_epochs            = 20,
    per_device_train_batch_size = 4,
    per_device_eval_batch_size  = 4,
    save_steps                  = 500,
    save_total_limit            = 2,
    logging_dir                 = "logs",
    logging_steps               = 50,
    eval_strategy               = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    greater_is_better           = False,
    learning_rate               = 3e-4,
    weight_decay                = 0.1,
    warmup_steps                = 100,
    lr_scheduler_type           = "cosine",
    report_to                   = "none",
    remove_unused_columns       = False,
    fp16                        = False,
)

trainer = Trainer(
    model         = model,
    args          = training_args,
    train_dataset = train_ds,
    eval_dataset  = val_ds,
)

print("Starting training for 20 epochs...")
trainer.train()

tokenizer.save_pretrained("t5_meeting_model_v3")
model.save_pretrained("t5_meeting_model_v3")
print("Model saved to t5_meeting_model_v3")

logs       = trainer.state.log_history
train_loss = [l["loss"]      for l in logs if "loss"      in l and "eval_loss" not in l]
eval_loss  = [l["eval_loss"] for l in logs if "eval_loss" in l]

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_loss, marker="o", markersize=3, color="#EA580C")
plt.title("Training Loss")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.grid(True, alpha=0.3)
plt.subplot(1,2,2)
plt.plot(eval_loss, marker="s", markersize=4, color="#2563EB")
plt.title("Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.grid(True, alpha=0.3)
plt.suptitle("T5 Fine-tuning - Combined Data 20 Epochs", fontsize=13)
plt.tight_layout()
plt.savefig("training_loss_v3.png", dpi=150)
plt.show()
print("Graph saved to training_loss_v3.png")
if train_loss: print("Final train loss: " + str(round(train_loss[-1], 4)))
if eval_loss:  print("Best val loss:    " + str(round(min(eval_loss), 4)))
