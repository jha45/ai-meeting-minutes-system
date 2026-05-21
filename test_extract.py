
import sys
sys.path.insert(0, ".")
from app import extract_minutes_from_transcript

transcript = "The meeting was called to order at 10 am on March 15, 2026. Present were John Smith, Sarah Johnson and Ram Bahadur. The meeting was chaired by John Smith and held at conference room A. First agenda item was the quarterly budget. The team reviewed the Q1 expenses. It was decided that the budget for Q2 will be increased by 15%. Sarah Johnson agreed to prepare the revised budget report by March 20. The second agenda item was the new website launch. Ram Bahadur presented the current progress. The team approved the new website design. Ram Bahadur completed the development by April 1. There being no further business, the meeting was closed."

result = extract_minutes_from_transcript(transcript, {})

print(chr(10) + "=== DECISIONS ===")
for d in result["decisions"]:
    print("  - " + d)

print(chr(10) + "=== ACTIONS ===")
for a in result["actions"]:
    task = a["task"] if isinstance(a, dict) else a
    print("  - " + task)

print(chr(10) + "=== KEY POINTS ===")
for p in result["points"]:
    print("  - " + p)
