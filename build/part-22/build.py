"""Build spec.json for ML, Line by Line - part 22 (bigram language model).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-22-bigram-model.py), recording the trace ----
vocab = ["low", "_", "e", "r"]
text = "low _ low e r _ low _ low _ low e r".split()
ids = np.array([vocab.index(w) for w in text])
C = np.zeros((4, 4), dtype=int)
for a, b in zip(ids, ids[1:]):
    C[a, b] += 1
P = C / C.sum(axis=1, keepdims=True)
rng = np.random.default_rng(2)
t = 0
out = [vocab[t]]
outRow, outCol = [], []
for _ in range(5):
    outRow.append(int(t))
    t = rng.choice(4, p=P[t])
    outCol.append(int(t))
    out.append(vocab[t])
term = " ".join(out)
assert term == "low _ low e r _", term
assert C.tolist() == [[0, 3, 2, 0], [4, 0, 0, 0], [0, 0, 0, 2], [0, 1, 0, 0]]
pairs = [(int(a), int(b)) for a, b in zip(ids, ids[1:])]
groups = [(0, 1), (0, 2), (1, 0), (2, 3), (3, 1)]
pairsAt = [[i for i, p in enumerate(pairs) if p == g] for g in groups]
assert [len(x) for x in pairsAt] == [3, 2, 4, 2, 1]
v = dict(vocab=vocab, ids=[int(i) for i in ids], C=C.tolist(), P=[[float(round(x, 2)) for x in r] for r in P],
         out=out, outRow=outRow, outCol=outCol, pairsAt=pairsAt)
assert outRow == [0, 1, 0, 2, 3] and outCol == [1, 0, 2, 3, 1]

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq_ = [('task', 'Here is the task'), ('text13', 'Our text is thirteen'), ('trick', 'The trick: look'), ('can', 'Can a table of counts'),
        ('l1', 'Line one, import'), ('l2', 'Line two, vocab'), ('l3', 'Line three, text'), ('l4', 'Line four, np'), ('l5', 'Line five, np'),
        ('rowcol', 'Row is the token'), ('l6', 'Line six loops'), ('l7', 'Line seven, C'), ('l8', 'Line eight, C'), ('l9', 'Line nine, rng'),
        ('l10', 'Line ten, t'), ('l11', 'Line eleven, out'), ('l12', 'Line twelve repeats'), ('l13', 'Line thirteen, rng'),
        ('l14', 'Line fourteen appends'), ('l15', 'Line fifteen prints'), ('run', 'Now run it'), ('step1', 'Step one. The text'),
        ('ev1', 'Low is followed by underscore'), ('ev1b', 'and by e two times'), ('ch0', 'so the chances are zero point six'),
        ('ev2', 'Underscore is always followed'), ('ch1', 'so its chance is one'), ('ev3', 'E is always followed'), ('ev4', 'R is followed'),
        ('write', 'Now write'), ('g0', 'Start at low'), ('g1', 'The draw picks underscore'), ('g2', 'From underscore, the only'),
        ('g3', 'From low, this time'), ('g4', 'Then r'), ('g5', 'then underscore'), ('printout', 'The printout'), ('recap', 'So the recap'),
        ('rc1', 'a bigram model counts'), ('rc2', 'turns the counts into chances'), ('rc3', 'and draws the next token'), ('teaser', 'But it only ever')]
for kk, pp in seq_: A[kk] = W.at(pp)
flat = [A[k] for k, _ in seq_]
assert all(x < y for x, y in zip(flat, flat[1:])), [(k, round(A[k], 2)) for k, _ in seq_]
A['gen'] = [A['g0'], A['g1'], A['g2'], A['g3'], A['g4'], A['g5']]
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-22-bigram-model.py')]
code = [[l, ''] for l in code if l != '']
assert len(code) == 15

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'text: 13 tokens', c='need')
S.add(A['trick'], '', '', 'count what comes next', c='ok')
S.add(A['can'], '', '', 'can counts pick the next token?', c='bad')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'vocab: 4 tokens = 4 rows', c='need', hl=[2])
S.add(A['l3'], '', '', 'split: string -> list', c='ok', hl=[3])
S.add(A['l4'], '', '', 'words -> row numbers', c='x', hl=[4])
S.add(A['l5'], '', '', 'np.zeros: 4x4 table', c='need', hl=[5])
S.add(A['l6'], '', '', 'a, b: token and its next', c='ok', hl=[6])
S.add(A['l7'], '', '', 'one tally in cell [a, b]', c='ok', hl=[7])
S.add(A['l8'], '', '', 'counts / row total = chances', c='x', hl=[8])
S.add(A['l9'], '', '', 'rng with seed 2', c='need', hl=[9])
S.add(A['l10'], '', '', 't = 0: start at low', c='ok', hl=[10])
S.add(A['l11'], '', '', 'out: the written text', c='need', hl=[11])
S.add(A['l12'], '', '', 'repeat 5 times', c='ok', hl=[12])
S.add(A['l13'], '', '', 'choice: draw by chance', c='x', hl=[13])
S.add(A['l14'], '', '', 'append the new word', c='ok', hl=[14])
S.add(A['l15'], '', '', 'print the words', c='x', hl=[15])
S.add(A['run'], '', '', 'run it', hl=[5])
S.add(A['step1'], '', '', 'step one: 12 pairs', c='need', hl=[6, 7])
S.add(A['ch0'], '', '', 'counts become chances', c='ok', hl=[8])
S.add(A['write'], '', '', 'now write', c='need', hl=[12])
S.add(A['g1'], '', '', 'low: draw -> underscore', c='x', hl=[13])
S.add(A['g3'], '', '', 'low again: draw -> e', c='x', hl=[13])
S.add(A['printout'], '', '', 'the printout', hl=[15])
S.add(A['recap'], '', '', 'count, chances, draw', c='need')
S.add(A['rc1'], '', '', 'count which follows which', c='x', hl=[6, 7])
S.add(A['rc2'], '', '', 'counts into chances', c='need', hl=[8])
S.add(A['rc3'], '', '', 'draw, again and again', c='ok', hl=[12, 13])
S.add(A['teaser'], '', '', 'part 23: attention', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='bigram',
            series='ML, LINE BY LINE', part='PART 22', file='bigram-model.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'zeros', 'zip', 'sum', 'default_rng', 'choice', 'append', 'join', 'split', 'index', 'range', 'print', 'np'],
            code=code, cmCol=28, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Bigram language model', sub='15 lines of NumPy, a table of counts writes text'),
                    dict(t=A['recap'], text='Bigram language model', sub='count, chances, draw', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
