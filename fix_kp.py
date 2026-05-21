lines = open('app.py').read().split('\n')
for i, l in enumerate(lines):
    if 'sentences[:12]' in l:
        print(f"Found at line {i+1}: {repr(l)}")
        lines[i] = '        points = clean_list([s for s in sentences if len(s) > 20][:15])'
        print(f"Replaced with:  {repr(lines[i])}")
        break
else:
    print("Not found — searching for points assignment:")
    for i, l in enumerate(lines):
        if 'points' in l and 'clean_list' in l and 'sentences' in l:
            print(f"Line {i+1}: {repr(l)}")

open('app.py', 'w').write('\n'.join(lines))
print("Done")
