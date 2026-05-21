"""
evaluate_wer.py
---------------
Runs Whisper transcription on each audio file in ground_truth.json,
computes Word Error Rate (WER) and additional metrics, then saves
results to wer_results.json for display in the evaluation dashboard.

Usage:
    python evaluate_wer.py --ground_truth ground_truth.json --output wer_results.json
"""

import json
import re
import argparse
from pathlib import Path
from datetime import datetime


# ─── WER Core ─────────────────────────────────────────────────────────────────
def normalize(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein_words(ref_words, hyp_words):
    """
    Compute word-level Levenshtein distance.
    Returns (substitutions, deletions, insertions, distance).
    """
    n, m = len(ref_words), len(hyp_words)
    # dp[i][j] = (dist, S, D, I)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d, s, dl, ins = dp[i - 1][j - 1]
                dp[i][j] = (d, s, dl, ins)
            else:
                # substitution
                sub_d, sub_s, sub_dl, sub_i = dp[i - 1][j - 1]
                sub = (sub_d + 1, sub_s + 1, sub_dl, sub_i)
                # deletion
                del_d, del_s, del_dl, del_i = dp[i - 1][j]
                delet = (del_d + 1, del_s, del_dl + 1, del_i)
                # insertion
                ins_d, ins_s, ins_dl, ins_i = dp[i][j - 1]
                insert = (ins_d + 1, ins_s, ins_dl, ins_i + 1)
                # pick minimum
                dp[i][j] = min(sub, delet, insert, key=lambda x: x[0])

    dist, S, D, I = dp[n][m]
    return S, D, I, dist


def compute_wer(reference, hypothesis):
    """
    Returns a dict with:
        wer          – Word Error Rate (0.0–1.0+)
        wer_pct      – WER as percentage
        substitutions, deletions, insertions
        ref_words    – number of reference words
        hyp_words    – number of hypothesis words
        correct      – correctly matched words
        accuracy_pct – word accuracy
    """
    ref_words = normalize(reference).split()
    hyp_words = normalize(hypothesis).split()

    if not ref_words:
        return {
            "wer": 0.0, "wer_pct": 0.0,
            "substitutions": 0, "deletions": 0, "insertions": 0,
            "ref_words": 0, "hyp_words": len(hyp_words),
            "correct": 0, "accuracy_pct": 0.0,
        }

    S, D, I, dist = levenshtein_words(ref_words, hyp_words)
    N = len(ref_words)
    wer = dist / N
    correct = N - S - D
    accuracy = max(0, correct / N) * 100

    return {
        "wer":           round(wer, 4),
        "wer_pct":       round(wer * 100, 2),
        "substitutions": S,
        "deletions":     D,
        "insertions":    I,
        "ref_words":     N,
        "hyp_words":     len(hyp_words),
        "correct":       correct,
        "accuracy_pct":  round(accuracy, 2),
    }


# ─── F1 helpers for decisions / actions / points ───────────────────────────────
def token_overlap_f1(reference_list, hypothesis_list):
    """
    Macro-averaged token-level F1 for lists of sentences.
    Each ref sentence is matched to its best hypothesis counterpart.
    """
    if not reference_list:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    ref_tokens  = [set(normalize(s).split()) for s in reference_list]
    hyp_tokens  = [set(normalize(s).split()) for s in hypothesis_list]

    precisions, recalls, f1s = [], [], []
    for rt in ref_tokens:
        if not rt:
            continue
        best_f1, best_p, best_r = 0.0, 0.0, 0.0
        for ht in hyp_tokens:
            if not ht:
                continue
            overlap = len(rt & ht)
            p = overlap / len(ht) if ht else 0.0
            r = overlap / len(rt) if rt else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            if f > best_f1:
                best_f1, best_p, best_r = f, p, r
        precisions.append(best_p)
        recalls.append(best_r)
        f1s.append(best_f1)

    return {
        "precision": round(sum(precisions) / len(precisions) * 100, 1) if precisions else 0.0,
        "recall":    round(sum(recalls)    / len(recalls)    * 100, 1) if recalls    else 0.0,
        "f1":        round(sum(f1s)        / len(f1s)        * 100, 1) if f1s        else 0.0,
    }


# ─── Main evaluation ───────────────────────────────────────────────────────────
def evaluate(ground_truth_path, output_path, use_whisper=True):
    with open(ground_truth_path, "r") as f:
        ground_truth = json.load(f)

    results = []
    overall_wer_sum = 0.0
    total_ref_words = 0
    total_errors    = 0

    if use_whisper:
        import whisper
        print("Loading Whisper model (base)…")
        model = whisper.load_model("base")

    for idx, entry in enumerate(ground_truth):
        audio_path  = entry["audio_file"]
        ground_text = entry["ground_truth_transcript"]
        label       = Path(audio_path).name

        print(f"\n[{idx+1}/{len(ground_truth)}] Processing: {label}")

        # ── Transcribe ────────────────────────────────────────────────────────
        if use_whisper:
            if not Path(audio_path).exists():
                print(f"  ⚠  File not found: {audio_path} — skipping")
                continue
            result    = model.transcribe(audio_path, fp16=False, language="en",
                                         beam_size=5, best_of=5, temperature=0.0)
            hypothesis = result["text"].strip()
        else:
            # Offline demo mode: use ground truth as hypothesis with synthetic errors
            words = ground_text.split()
            # Simulate ~15% WER for demo
            import random; random.seed(idx * 42)
            hyp_words = []
            for w in words:
                r = random.random()
                if r < 0.07:
                    hyp_words.append("uh")        # substitution
                elif r < 0.12:
                    pass                           # deletion
                else:
                    hyp_words.append(w)
            hypothesis = " ".join(hyp_words)

        # ── WER ───────────────────────────────────────────────────────────────
        wer_metrics = compute_wer(ground_text, hypothesis)
        print(f"  WER: {wer_metrics['wer_pct']:.1f}%  "
              f"(S={wer_metrics['substitutions']} D={wer_metrics['deletions']} "
              f"I={wer_metrics['insertions']})")

        # ── Extraction F1 (decisions / actions / points) ──────────────────────
        # These would use your actual extraction pipeline in production.
        # For now we provide the framework — hook in extract_minutes_from_transcript
        # to get real hypothesis lists.
        from app import extract_minutes_from_transcript  # noqa: E402
        try:
            extracted = extract_minutes_from_transcript(hypothesis, {})
            dec_f1    = token_overlap_f1(entry.get("ground_truth_decisions", []), extracted["decisions"])
            act_f1    = token_overlap_f1(entry.get("ground_truth_actions",   []), [a["task"] if isinstance(a, dict) else a for a in extracted["actions"]])
            pts_f1    = token_overlap_f1(entry.get("ground_truth_points",    []), extracted["points"])
        except Exception as e:
            print(f"  ⚠  Extraction error: {e}")
            dec_f1 = act_f1 = pts_f1 = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        overall_wer_sum += wer_metrics["wer"]
        total_ref_words += wer_metrics["ref_words"]
        total_errors    += wer_metrics["substitutions"] + wer_metrics["deletions"] + wer_metrics["insertions"]

        results.append({
            "label":        label,
            "audio_file":   audio_path,
            "hypothesis":   hypothesis,
            "reference":    ground_text,
            "wer_metrics":  wer_metrics,
            "dec_f1":       dec_f1,
            "act_f1":       act_f1,
            "pts_f1":       pts_f1,
        })

    # ── Aggregate ─────────────────────────────────────────────────────────────
    n = len(results)
    avg_wer      = round(overall_wer_sum / n * 100, 2) if n else 0.0
    global_wer   = round(total_errors / total_ref_words * 100, 2) if total_ref_words else 0.0
    avg_accuracy = round(sum(r["wer_metrics"]["accuracy_pct"] for r in results) / n, 2) if n else 0.0

    output = {
        "generated_at":     datetime.utcnow().isoformat() + "Z",
        "model":            "whisper-base",
        "num_files":        n,
        "avg_wer_pct":      avg_wer,
        "global_wer_pct":   global_wer,
        "avg_accuracy_pct": avg_accuracy,
        "results":          results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  Files evaluated : {n}")
    print(f"  Average WER     : {avg_wer:.2f}%")
    print(f"  Global WER      : {global_wer:.2f}%")
    print(f"  Avg Accuracy    : {avg_accuracy:.2f}%")
    print(f"  Results saved   → {output_path}")
    print(f"{'='*50}")

    return output


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Whisper WER against ground truth")
    parser.add_argument("--ground_truth", default="ground_truth.json")
    parser.add_argument("--output",       default="wer_results.json")
    parser.add_argument("--demo",         action="store_true",
                        help="Run in demo mode (no actual audio files needed)")
    args = parser.parse_args()

    evaluate(
        ground_truth_path = args.ground_truth,
        output_path       = args.output,
        use_whisper       = not args.demo,
    )














