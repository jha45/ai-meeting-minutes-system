import os
import json
import sys
sys.path.insert(0, '.')
from app import extract_minutes_from_transcript

transcript_dir = 'dataset/transcripts'
output_file = 'dataset/training_data_full.json'

files = sorted(os.listdir(transcript_dir))
print('Found ' + str(len(files)) + ' transcript files')

all_data = []
for i, fname in enumerate(files):
    if not fname.endswith('.txt'):
        continue
    fpath = os.path.join(transcript_dir, fname)
    transcript = open(fpath).read().strip()
    if len(transcript) < 50:
        print('Skipping ' + fname)
        continue
    print('[' + str(i+1) + '/' + str(len(files)) + '] ' + fname)
    try:
        result = extract_minutes_from_transcript(transcript, {})
        decisions = result.get('decisions', [])
        raw_actions = result.get('actions', [])
        actions = [a['task'] if isinstance(a, dict) else str(a) for a in raw_actions]
        points = result.get('points', [])
        lines = []
        if decisions:
            lines.append('Decisions:')
            lines.extend(decisions)
        if actions:
            lines.append('Actions:')
            lines.extend(actions)
        if points:
            lines.append('Key Points:')
            lines.extend(points)
        output_text = chr(10).join(lines)
        if output_text.strip():
            all_data.append({'input': transcript[:2000], 'output': output_text})
            print('  OK: ' + str(len(decisions)) + ' decisions, ' + str(len(actions)) + ' actions, ' + str(len(points)) + ' points')
        else:
            print('  Skipped - no content')
    except Exception as e:
        print('  Error: ' + str(e))

print('Total samples: ' + str(len(all_data)))
json.dump(all_data, open(output_file, 'w'), indent=2)
print('Saved to ' + output_file)
