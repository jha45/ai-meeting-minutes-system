# train_t5.py
import json
from datasets import Dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments

# -------------------------
# Load the training dataset
# -------------------------
with open("dataset/training_data.json", "r") as f:
    data = json.load(f)

# Check keys
print("Keys in first example:", data[0].keys())

# Convert to HuggingFace Dataset
dataset = Dataset.from_list(data)

# -------------------------
# Load T5 tokenizer & model
# -------------------------
tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

# -------------------------
# Preprocessing function
# -------------------------
def preprocess(example):
    # Ensure input and output are strings
    input_text = str(example.get("input", "") or "")
    output_text = str(example.get("output", "") or "")

    # Skip empty examples
    if input_text.strip() == "" or output_text.strip() == "":
        return {"input_ids": [], "attention_mask": [], "labels": []}

    # Tokenize input
    input_enc = tokenizer(
        text=input_text,
        max_length=512,
        truncation=True,
        padding="max_length"
    )

    # Tokenize target/output
    label_enc = tokenizer(
        text_target=output_text,
        max_length=512,
        truncation=True,
        padding="max_length"
    )

    return {
        "input_ids": input_enc["input_ids"],
        "attention_mask": input_enc["attention_mask"],
        "labels": label_enc["input_ids"]
    }

# -------------------------
# Filter out empty examples
# -------------------------
dataset = dataset.filter(lambda x: x.get("input") and x.get("output"))

# -------------------------
# Tokenize dataset
# -------------------------
tokenized_dataset = dataset.map(preprocess, batched=False)

# -------------------------
# Training arguments
# -------------------------
training_args = TrainingArguments(
    output_dir="t5_meeting_model",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    save_steps=500,
    save_total_limit=2,
    logging_dir="logs",
    logging_steps=50,
    learning_rate=5e-5,
    weight_decay=0.01,
    report_to="none",  # Avoids WandB errors if not installed
    remove_unused_columns=False
)

# -------------------------
# Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# -------------------------
# Start training
# -------------------------
trainer.train()

# -------------------------
# Save tokenizer & model
# -------------------------
tokenizer.save_pretrained("t5_meeting_model")
model.save_pretrained("t5_meeting_model")

print("Training complete! Model saved to 't5_meeting_model'")

# =========================
# GRAPH GENERATION CODE
# =========================

import matplotlib.pyplot as plt

logs = trainer.state.log_history

train_loss = []
eval_loss = []

for log in logs:
    if "loss" in log:
        train_loss.append(log["loss"])
    if "eval_loss" in log:
        eval_loss.append(log["eval_loss"])

print("Train loss values:", train_loss)
print("Eval loss values:", eval_loss)

# Plot graph
plt.figure(figsize=(12,5))

# Training Loss
plt.subplot(1,2,1)
plt.plot(train_loss, marker='o')
plt.title("Training Loss")
plt.xlabel("Steps")
plt.ylabel("Loss")

# Validation Loss
plt.subplot(1,2,2)
plt.plot(eval_loss, marker='s')
plt.title("Validation Loss")
plt.xlabel("Steps")
plt.ylabel("Loss")

plt.tight_layout()
plt.show()

