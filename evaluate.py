# evaluate.py
import os
import sys
import json
import whisper
from jiwer import wer, cer
from rouge_score import rouge_scorer
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import extract_minutes_from_transcript, app as flask_app

with open("ground_truth.json", "r") as f:
    TEST_CASES = json.load(f)

# Use whisper model from app.py to avoid loading twice
from app import whisper_model

rouge = rouge_scorer.RougeScorer(
    ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
)

def compute_rouge(reference_list, predicted_list):
    ref  = " ".join(reference_list).lower().strip()
    pred = " ".join(predicted_list).lower().strip()
    if not ref or not pred:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    scores = rouge.score(ref, pred)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 3),
        "rouge2": round(scores["rouge2"].fmeasure, 3),
        "rougeL": round(scores["rougeL"].fmeasure, 3),
    }

def compute_f1(predicted_list, ground_truth_list):
    pred_tokens = set(" ".join(predicted_list).lower().split())
    gt_tokens   = set(" ".join(ground_truth_list).lower().split())
    if not pred_tokens or not gt_tokens:
        return 0.0
    tp        = len(pred_tokens & gt_tokens)
    precision = tp / len(pred_tokens)
    recall    = tp / len(gt_tokens)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 3)

def normalize(text):
    return text.lower().strip()

results = []

for i, case in enumerate(TEST_CASES):
    print(f"\n{'='*55}")
    print(f"  Test Case {i+1}: {case['audio_file']}")
    print(f"{'='*55}")

    if not os.path.exists(case["audio_file"]):
        print(f"  ERROR: Audio file not found — skipping.")
        continue

    print("  [1/4] Transcribing audio...")
    result     = whisper_model.transcribe(case["audio_file"], verbose=False)
    transcript = result["text"].strip()
    print(f"  Transcript preview: {transcript[:80]}...")

    gt_transcript = case["ground_truth_transcript"]
    transcription_wer = round(wer(normalize(gt_transcript), normalize(transcript)) * 100, 2)
    transcription_cer = round(cer(normalize(gt_transcript), normalize(transcript)) * 100, 2)
    print(f"  WER: {transcription_wer}%   CER: {transcription_cer}%")

    print("  [2/4] Extracting minutes...")
    metadata = {"duration_seconds": int(result.get("duration", 0) or 0)}
    with flask_app.app_context():
        minutes = extract_minutes_from_transcript(transcript, metadata)

    print("  [3/4] Scoring decisions and actions...")
    dec_rouge = compute_rouge(case["ground_truth_decisions"], minutes["decisions"])
    dec_f1    = compute_f1(minutes["decisions"], case["ground_truth_decisions"])
    print(f"  Decisions  ROUGE-L: {dec_rouge['rougeL']}   F1: {dec_f1}")
    print(f"  Predicted decisions:")
    for d in minutes["decisions"]:
        print(f"    - {d}")

    act_list  = [a["task"] if isinstance(a, dict) else str(a) for a in minutes["actions"]]
    act_rouge = compute_rouge(case["ground_truth_actions"], act_list)
    act_f1    = compute_f1(act_list, case["ground_truth_actions"])
    print(f"  Actions    ROUGE-L: {act_rouge['rougeL']}   F1: {act_f1}")
    print(f"  Predicted actions:")
    for a in act_list:
        print(f"    - {a}")

    pts_rouge = compute_rouge(case["ground_truth_points"], minutes["points"])
    pts_f1    = compute_f1(minutes["points"], case["ground_truth_points"])
    print(f"  Key points ROUGE-L: {pts_rouge['rougeL']}   F1: {pts_f1}")

    print("  [4/4] Checking metadata...")
    extracted_members = [m["name"] if isinstance(m, dict) else str(m) for m in minutes.get("members", [])]
    members_f1 = compute_f1(extracted_members, case.get("ground_truth_members", []))
    print(f"  Members F1: {members_f1}")

    chair_correct = normalize(minutes.get("chairperson", "")) == normalize(case.get("ground_truth_chairperson", ""))
    venue_correct = normalize(minutes.get("venue", ""))        == normalize(case.get("ground_truth_venue", ""))
    print(f"  Chairperson: {'YES' if chair_correct else 'NO'} (got: '{minutes.get('chairperson','')}' | expected: '{case.get('ground_truth_chairperson','')}')")
    print(f"  Venue:       {'YES' if venue_correct else 'NO'} (got: '{minutes.get('venue','')}' | expected: '{case.get('ground_truth_venue','')}')")

    results.append({
        "Test Case":            f"Case {i+1}",
        "WER (%)":              transcription_wer,
        "CER (%)":              transcription_cer,
        "Dec ROUGE-1":          dec_rouge["rouge1"],
        "Dec ROUGE-2":          dec_rouge["rouge2"],
        "Dec ROUGE-L":          dec_rouge["rougeL"],
        "Dec F1":               dec_f1,
        "Act ROUGE-1":          act_rouge["rouge1"],
        "Act ROUGE-2":          act_rouge["rouge2"],
        "Act ROUGE-L":          act_rouge["rougeL"],
        "Act F1":               act_f1,
        "KP ROUGE-1":           pts_rouge["rouge1"],
        "KP ROUGE-2":           pts_rouge["rouge2"],
        "KP ROUGE-L":           pts_rouge["rougeL"],
        "KP F1":                pts_f1,
        "Members F1":           members_f1,
        "Chairperson OK":       "Yes" if chair_correct else "No",
        "Venue OK":             "Yes" if venue_correct else "No",
    })

print(f"\n{'='*55}")
print("  OVERALL SUMMARY")
print(f"{'='*55}")

df = pd.DataFrame(results)
print(df.to_string(index=False))

df.to_excel("accuracy_report.xlsx", index=False)
print("\nReport saved to accuracy_report.xlsx")