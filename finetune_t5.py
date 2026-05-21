import json
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import T5ForConditionalGeneration, T5Tokenizer
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW

MODEL_PATH = "t5_meeting_model"
DATA_PATH  = "training_data/finetune_dataset.json"
EPOCHS     = 10
BATCH_SIZE = 2
LR         = 3e-4

class MinutesDataset(Dataset):
    def __init__(self, data, tokenizer, max_input=512, max_target=256):
        self.tokenizer  = tokenizer
        self.max_input  = max_input
        self.max_target = max_target
        self.pairs = []
        for item in data:
            self.pairs.append((item["decisions_input"],  item["decisions_output"]))
            self.pairs.append((item["actions_input"],    item["actions_output"]))
            self.pairs.append((item["points_input"],     item["points_output"]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        inp = self.tokenizer(
            src, max_length=self.max_input,
            truncation=True, padding="max_length", return_tensors="pt")
        tgt_enc = self.tokenizer(
            tgt, max_length=self.max_target,
            truncation=True, padding="max_length", return_tensors="pt")
        labels = tgt_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids":      inp["input_ids"].squeeze(),
            "attention_mask": inp["attention_mask"].squeeze(),
            "labels":         labels,
        }

def compute_accuracy(logits, labels):
    preds = torch.argmax(logits, dim=-1)
    mask  = labels != -100
    correct = (preds == labels) & mask
    return correct.sum().item() / mask.sum().item() if mask.sum().item() > 0 else 0.0

print("Loading model...")
tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model     = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)

with open(DATA_PATH) as f:
    data = json.load(f)

full_dataset = MinutesDataset(data, tokenizer)

# Split 80% train 20% validation
val_size   = max(1, int(0.2 * len(full_dataset)))
train_size = len(full_dataset) - val_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

optimizer = AdamW(model.parameters(), lr=LR)

train_losses, val_losses         = [], []
train_accuracies, val_accuracies = [], []

print(f"Training on {train_size} examples, validating on {val_size} examples for {EPOCHS} epochs...")

for epoch in range(EPOCHS):
    # ── Training ──────────────────────────────────────────────────────────────
    model.train()
    total_loss, total_acc, steps = 0, 0, 0
    for batch in train_loader:
        optimizer.zero_grad()
        outputs = model(
            input_ids      = batch["input_ids"],
            attention_mask = batch["attention_mask"],
            labels         = batch["labels"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        acc = compute_accuracy(outputs.logits, batch["labels"])
        total_loss += loss.item()
        total_acc  += acc
        steps      += 1

    avg_train_loss = total_loss / steps
    avg_train_acc  = total_acc  / steps
    train_losses.append(avg_train_loss)
    train_accuracies.append(avg_train_acc)

    # ── Validation ────────────────────────────────────────────────────────────
    model.eval()
    val_loss, val_acc, val_steps = 0, 0, 0
    with torch.no_grad():
        for batch in val_loader:
            outputs = model(
                input_ids      = batch["input_ids"],
                attention_mask = batch["attention_mask"],
                labels         = batch["labels"])
            acc = compute_accuracy(outputs.logits, batch["labels"])
            val_loss += outputs.loss.item()
            val_acc  += acc
            val_steps += 1

    avg_val_loss = val_loss / val_steps
    avg_val_acc  = val_acc  / val_steps
    val_losses.append(avg_val_loss)
    val_accuracies.append(avg_val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} — "
          f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.4f}")

# ── Save model ────────────────────────────────────────────────────────────────
print("Saving fine-tuned model...")
model.save_pretrained(MODEL_PATH)
tokenizer.save_pretrained(MODEL_PATH)
print("Done — model saved to", MODEL_PATH)

# ── Plot graphs ───────────────────────────────────────────────────────────────
epochs_range = range(1, EPOCHS + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss graph
ax1.plot(epochs_range, train_losses,    'b-o', label='Training Loss',   linewidth=2, markersize=5)
ax1.plot(epochs_range, val_losses,      'o-',  label='Validation Loss', linewidth=2, markersize=5, color='orange')
ax1.set_title('Training and Validation Loss',     fontsize=14, fontweight='bold')
ax1.set_xlabel('Epochs', fontsize=12)
ax1.set_ylabel('Loss',   fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(list(epochs_range))

# Accuracy graph
ax2.plot(epochs_range, train_accuracies, 'b-o', label='Training Accuracy',   linewidth=2, markersize=5)
ax2.plot(epochs_range, val_accuracies,   'o-',  label='Validation Accuracy', linewidth=2, markersize=5, color='orange')
ax2.set_title('Training and Validation Accuracy',     fontsize=14, fontweight='bold')
ax2.set_xlabel('Epochs',   fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(list(epochs_range))

plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
print("Graph saved as training_results.png")
plt.show()