import json

# Load existing training data
with open("dataset/training_data.json", "r") as f:
    meetings = json.load(f)

t5_data = []
for m in meetings:
    transcript = m["transcript"]
    summary = "Decisions: " + "; ".join(m.get("decisions", [])) + \
              " | Actions: " + "; ".join(m.get("actions", [])) + \
              " | Key Points: " + "; ".join(m.get("points", []))
    t5_data.append({"input": transcript, "target": summary})

# Save T5-ready data
with open("dataset/t5_training.json", "w") as f:
    json.dump(t5_data, f, indent=2)

print("T5 training data prepared!")

