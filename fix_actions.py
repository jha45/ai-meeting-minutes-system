lines = open('app.py').read().split('\n')
for i, l in enumerate(lines):
    # Find is_valid_decision and remove 'agreed' from triggering it
    if "'it was agreed'" in l and 'decision' in '\n'.join(lines[max(0,i-10):i+10]).lower():
        print(f"Found at line {i+1}: {repr(l)}")
        # Remove 'it was agreed' from decision keywords so Sarah Johnson
        # agreed to prepare goes to actions instead
        lines[i] = l.replace("'it was agreed', ", "")
        print(f"Fixed: {repr(lines[i])}")
        break

open('app.py', 'w').write('\n'.join(lines))
print("Done")
