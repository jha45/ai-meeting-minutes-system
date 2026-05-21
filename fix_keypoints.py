lines = open('app.py').read().split('\n')
new_lines = []
for line in lines:
    # Fix actions heuristic — add 'agreed to prepare' as action not decision
    if "'agreed to prepare', 'agreed to send'," in line:
        new_lines.append(line)
        continue
    new_lines.append(line)

content = '\n'.join(new_lines)

# Fix key points — use more sentences not just ones with keywords
old = "        points       = clean_list(sentences[:12])"
new = """        # Use all meaningful sentences as key points
        all_sents = [s for s in sentences if len(s) > 20]
        points = clean_list(all_sents[:15])"""

content = content.replace(old, new)
open('app.py', 'w').write(content)
print("Done")
