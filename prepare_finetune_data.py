import json
import re
from pathlib import Path

TRAINING_JSON = Path("dataset/training_data.json")
MERGED_DIR    = Path("dataset/merged")
SUMMARIES_DIR = Path("dataset/summaries")
OUTPUT_FILE   = Path("training_data/finetune_dataset.json")

SKIP_FILES = [
    "Education_Awards__Course_Rep_Awards(48k).txt",
    "Education_Awards__Student_Council_Awards(48k).txt",
    "Education_Awards__Teaching_Awards(48k) (1).txt",
    "HIS_101__8__-_First_Zoom_Class_Session_from_Aug_18th,_2020(48k).txt",
    "HIS_101_4__-_First_Zoom_Class_-_Monday,_August_17th.(48k).txt",
]

dataset = []

# ── SOURCE 1: training_data.json ──────────────────────────────────────────────
print("Loading training_data.json...")
with open(TRAINING_JSON) as f:
    raw_data = json.load(f)

for item in raw_data:
    transcript = (item.get("transcript") or item.get("input") or "").strip()
    if not transcript or len(transcript) < 100:
        continue

    decisions = item.get("decisions") or []
    actions   = item.get("actions")   or []
    points    = item.get("points")    or []

    decisions_text = ". ".join([
        d.strip() for d in decisions
        if d and len(d.strip()) > 15
        and "no specific" not in d.lower()
    ]) if isinstance(decisions, list) else ""

    actions_text = ". ".join([
        a.strip() for a in actions
        if a and len(a.strip()) > 15
    ]) if isinstance(actions, list) else ""

    points_text = ". ".join([
        p.strip() for p in points
        if p and len(p.strip()) > 15
    ]) if isinstance(points, list) else ""

    chunk = transcript[:2000]
    if decisions_text or actions_text or points_text:
        dataset.append({
            "decisions_input":  f"Extract only final decisions from this meeting: {chunk}",
            "decisions_output": decisions_text or "No decisions recorded.",
            "actions_input":    f"Extract only tasks assigned in this meeting: {chunk}",
            "actions_output":   actions_text   or "No action items recorded.",
            "points_input":     f"List the main topics discussed in this meeting: {chunk}",
            "points_output":    points_text    or "No key points recorded.",
        })

print(f"  → {len(dataset)} examples from training_data.json")

# ── SOURCE 2: merged transcripts + summaries ──────────────────────────────────
print("Loading merged transcripts with summaries...")
merged_added = 0

if MERGED_DIR.exists() and SUMMARIES_DIR.exists():
    for merged_file in sorted(MERGED_DIR.glob("*.txt")):

        if merged_file.name in SKIP_FILES:
            print(f"  Skipping non-meeting file: {merged_file.name}")
            continue

        summary_file = SUMMARIES_DIR / merged_file.name
        alt_summary  = SUMMARIES_DIR / (merged_file.stem + ".txt")

        if summary_file.exists():
            sf = summary_file
        elif alt_summary.exists():
            sf = alt_summary
        else:
            print(f"  No summary for {merged_file.name} — skipping")
            continue

        transcript   = merged_file.read_text(errors="ignore").strip()
        summary_text = sf.read_text(errors="ignore").strip()

        if len(transcript) < 100:
            continue

        decisions_text = ""
        actions_text   = ""
        points_text    = ""
        current        = None

        for line in summary_text.split("\n"):
            line = line.strip()
            if re.match(r'^decisions?:?$', line, re.IGNORECASE):
                current = "decisions"
            elif re.match(r'^actions?(\s+items?)?:?$', line, re.IGNORECASE):
                current = "actions"
            elif re.match(r'^key\s+points?:?$', line, re.IGNORECASE):
                current = "points"
            elif line and current == "decisions" and len(line) > 15:
                decisions_text += line + ". "
            elif line and current == "actions" and len(line) > 15:
                actions_text += line + ". "
            elif line and current == "points" and len(line) > 15:
                points_text += line + ". "

        chunk = transcript[:2000]
        dataset.append({
            "decisions_input":  f"Extract only final decisions from this meeting: {chunk}",
            "decisions_output": decisions_text.strip() or "No decisions recorded.",
            "actions_input":    f"Extract only tasks assigned in this meeting: {chunk}",
            "actions_output":   actions_text.strip()   or "No action items recorded.",
            "points_input":     f"List the main topics discussed in this meeting: {chunk}",
            "points_output":    points_text.strip()    or "No key points recorded.",
        })
        merged_added += 1
        print(f"  Added: {merged_file.name}")

print(f"  → {merged_added} examples from merged transcripts")

# ── SAVE ──────────────────────────────────────────────────────────────────────
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_FILE, "w") as f:
    json.dump(dataset, f, indent=2)

print(f"\nTotal dataset — {len(dataset)} training examples ready")
print("Now run: python finetune_t5.py")