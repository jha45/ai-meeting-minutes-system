lines = open('app.py').read().split('\n')

# Find the line numbers
for i, l in enumerate(lines):
    if 'held at' in l:
        print(f"Line {i+1}: {repr(l)}")

# Replace lines 270 to 275 (0-indexed: 269 to 274)
# with the new simple venue extraction
new_lines = []
skip_until = -1
for i, line in enumerate(lines):
    if 'held at' in line and 'for p in' in line:
        skip_until = i + 5  # skip next 5 lines
        new_lines.append('    venue_match = re.search(r"held at ([^.!?]+)", lower)')
        new_lines.append('    if venue_match:')
        new_lines.append('        meta["venue"] = venue_match.group(1).strip().title()')
        print(f"Replaced at line {i+1}")
    elif i <= skip_until:
        continue
    else:
        new_lines.append(line)

open('app.py', 'w').write('\n'.join(new_lines))
print("Done")
