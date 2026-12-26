"""Build spec.json for ML, Line by Line - part 21 (tokenization / BPE).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-21-tokenization.py), recording the trace ----
tokens = list("low_lower")
states, srcs, pair_tabs, seq = [list(tokens)], [], [], None
for step in range(2):
    pairs = [a + " " + b for a, b in zip(tokens, tokens[1:])]
    if step == 0: seq = pairs[:]
    names, counts = np.unique(pairs, return_counts=True)
    first = sorted(range(len(names)), key=lambda k: pairs.index(names[k]))   # show in order of first appearance
    pair_tabs.append([[str(names[k]), int(counts[k])] for k in first])
    best = names[counts.argmax()]
    a, b = best.split()
    out, src, i = [], [], 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
            out.append(a + b); src.append([i, i + 1]); i += 2
        else:
            out.append(tokens[i]); src.append([i]); i += 1
    tokens = out
    states.append(list(tokens)); srcs.append(src)
term = f'{len(tokens)} {tokens}'
assert term == "5 ['low', '_', 'low', 'e', 'r']", term
assert states[1] == ['lo', 'w', '_', 'lo', 'w', 'e', 'r'] and len(pair_tabs[0]) == 6 and len(seq) == 8
v = dict(states=states, src=srcs, pairs=pair_tabs, seq=seq, seqAt=list(range(8)))

# ---- times from the voiceover ----
W = Words(words_path)
raw = json.load(open(words_path))
A = {}
seq_ = [('task', 'Here is the task'), ('trick', 'The trick: find'), ('can', 'Can a program find'), ('l1', 'Line one, import'), ('l2', 'Line two, tokens'),
        ('l3', 'Line three repeats'), ('l4', 'Line four, pairs'), ('l5', 'Line five, np'), ('l6', 'Line six, counts'), ('l7', 'Line seven, best'),
        ('l8', 'Line eight starts'), ('l9', 'Line nine loops'), ('l10', 'Line ten asks'), ('l11', 'Line eleven, if yes'), ('l13', 'Line thirteen, if not'),
        ('l14', 'Line fourteen, tokens'), ('l15', 'Line fifteen prints'), ('run', 'Now run it'), ('step1', 'Step one. The text')]
for kk, pp in seq_: A[kk] = W.at(pp)
i0 = [k for k, x in enumerate(raw) if x[0] == 'pairs:' and x[1] > A['step1']][0]
off = [1, 3, 5, 7, 9, 11, 13, 15]   # first word of each of the eight spoken pairs (the 7th is followed by "and")
A['seq'] = [raw[i0 + o][1] for o in off]
W.cursor = next(k for k, x in enumerate(W.words) if x[1] > A['seq'][-1])
seq2 = [('tie', 'A tie, and argmax'), ('glue1', 'Both l o pairs get glued'), ('step2', 'Step two. Now'), ('s2pairs', 'Now there are six pairs'),
        ('s2best', 'lo w shows up two times, more'), ('glue2', 'Glue it'), ('printout', 'The printout'), ('recap', 'So the recap'),
        ('rc1', 'tokenization counts the pairs'), ('rc2', 'glues the most common'), ('rc3', 'and repeats'), ('teaser', "you'll see a bigram")]
for kk, pp in seq2: A[kk] = W.at(pp)
flat = [A[k] for k, _ in seq_] + A['seq'] + [A[k] for k, _ in seq2]
assert all(x < y for x, y in zip(flat, flat[1:])), flat
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-21-tokenization.py')]
code = [[l, ''] for l in code if l != '']
assert len(code) == 15

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'text: low_lower, 9 letters', c='need')
S.add(A['trick'], '', '', 'glue the most common pair', c='ok')
S.add(A['can'], '', '', 'can a program find the pair?', c='bad')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'list: one piece per letter', c='need', hl=[2])
S.add(A['l3'], '', '', '2 merges', c='ok', hl=[3])
S.add(A['l4'], '', '', 'pairs: piece + right neighbour', c='need', hl=[4])
S.add(A['l5'], '', '', 'np.unique: distinct pairs + counts', c='x', hl=[5])
S.add(A['l6'], '', '', 'argmax: the biggest count', c='ok', hl=[6])
S.add(A['l7'], '', '', 'split the best pair into a, b', c='ok', hl=[7])
S.add(A['l8'], '', '', 'out: empty, i = 0', c='need', hl=[8])
S.add(A['l9'], '', '', 'loop over every piece', c='ok', hl=[9])
S.add(A['l10'], '', '', 'is this pair a, b?', c='need', hl=[10])
S.add(A['l11'], '', '', 'yes: glue, jump 2', c='ok', hl=[11])
S.add(A['l13'], '', '', 'no: copy, move 1', c='x', hl=[12, 13])
S.add(A['l14'], '', '', 'tokens = the merged list', c='ok', hl=[14])
S.add(A['l15'], '', '', 'print pieces left + pieces', c='x', hl=[15])
S.add(A['run'], '', '', 'run it', hl=[2])
S.add(A['step1'], '', '', 'step one: count the 8 pairs', c='need', hl=[4, 5])
S.add(A['tie'], '', '', 'a tie: l o and o w, 2 each', c='ok', hl=[6])
S.add(A['glue1'], '', '', 'glue l o: 9 pieces -> 7', c='ok', hl=[11])
S.add(A['step2'], '', '', 'step two', c='need', hl=[3])
S.add(A['s2pairs'], '', '', '6 pairs, lo w twice', c='x', hl=[4, 5])
S.add(A['glue2'], '', '', 'glue lo w: 7 pieces -> 5', c='ok', hl=[11])
S.add(A['printout'], '', '', 'the printout', hl=[15])
S.add(A['recap'], '', '', 'count, glue, repeat', c='need')
S.add(A['rc1'], '', '', 'count the pairs', c='x', hl=[4, 5])
S.add(A['rc2'], '', '', 'glue the most common', c='ok', hl=[11])
S.add(A['rc3'], '', '', 'repeat', c='ok', hl=[3])
S.add(A['teaser'], '', '', 'part 22: bigram model', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='tokens',
            series='ML, LINE BY LINE', part='PART 21', file='tokenization.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'unique', 'argmax', 'range', 'round', 'print', 'np', 'list', 'zip', 'split', 'append', 'len'],
            code=code, cmCol=28, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Tokenization', sub='15 lines of NumPy, gluing common pairs'),
                    dict(t=A['recap'], text='Tokenization', sub='count the pairs, glue, repeat', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
