content = open('experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py', encoding='utf-8').read()
old = (
    'def log(msg, also_print=True):\n'
    '    with open(LOG_FILE, "a", encoding="utf-8") as f:\n'
    '        f.write(msg + "\\n")\n'
    '    if also_print:\n'
    '        print(msg, flush=True)'
)
new = (
    'def log(msg, also_print=True):\n'
    '    with open(LOG_FILE, "a", encoding="utf-8") as f:\n'
    '        f.write(msg + "\\n")\n'
    '    if also_print:\n'
    '        try:\n'
    '            print(msg, flush=True)\n'
    '        except UnicodeEncodeError:\n'
    '            print(msg.encode("ascii", errors="replace").decode("ascii"), flush=True)'
)
assert old in content, "Pattern not found"
content = content.replace(old, new)
open('experiments/ATT_OPTIMIZATION_4PLD/run_experiments.py', 'w', encoding='utf-8').write(content)
print('Fixed log fn')

