import os
from collections import defaultdict

TRANSCRIPTS_DIR = "dataset/transcripts"
OUTPUT_DIR = "dataset/merged"

os.makedirs(OUTPUT_DIR, exist_ok=True)

meetings = defaultdict(list)

for file in os.listdir(TRANSCRIPTS_DIR):
    if file.endswith(".txt"):
        meeting_name = file.split("_chunk")[0]
        meetings[meeting_name].append(file)

for meeting, files in meetings.items():
    files.sort()
    out_path = os.path.join(OUTPUT_DIR, meeting + ".txt")

    with open(out_path, "w", encoding="utf-8") as out:
        for f in files:
            with open(os.path.join(TRANSCRIPTS_DIR, f), "r", encoding="utf-8") as inp:
                out.write(inp.read() + "\n")

