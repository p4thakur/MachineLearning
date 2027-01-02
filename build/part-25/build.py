"""Build spec.json for ML, Line by Line - part 25 (transformer block).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-25-transformer-block.py) ----
E = np.array([[2, 0], [0, 1], [2, 0], [1, 2], [1, 1]])
Wk = np.array([[0, 1], [1, 0]]); Wv = np.array([[1, 0], [0, 2]])
W1 = np.array([[1, -1], [-1, 1]]); W2 = np.array([[1, 0], [0, 2]])
x = E[4]; x0 = x
s = x @ (E[:4] @ Wk).T
e = np.exp(s); w = e / e.sum()
a = w @ (E[:4] @ Wv)
x1 = x + a
z = x1 @ W1
h = np.maximum(0, z)
m = h @ W2
x2 = x1 + m
term = str(x2.round(2))
assert term == "[2.32 5.21]", term
assert s.tolist() == [2, 1, 2, 3] and w.round(2).tolist() == [0.2, 0.07, 0.2, 0.53]
r2 = lambda v: [float(round(t, 2)) + 0.0 for t in v]
v = dict(x=r2(x0), a=r2(a), x1=r2(x1), z=r2(z), h=r2(h), m=r2(m), x2=r2(x2), w=r2(w))

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq_ = [('task', 'Here is the task'), ('l1', 'Line one, import'), ('l2', 'Line two, np'), ('l3', 'Line three, W'), ('l4', 'Line four, W'),
        ('l5', 'Line five, W'), ('l6', 'Line six, W'), ('l7', 'Line seven, x'), ('att', 'Lines eight to eleven'), ('l8', 'Line eight, s'),
        ('l9', 'Line nine, e'), ('l10', 'Line ten, w'), ('l11', 'Line eleven, a'), ('l12', 'Line twelve is the shortcut'),
        ('res', 'This is called a residual'), ('l13', 'Line thirteen, h'), ('l14', 'Line fourteen, x'), ('l15', 'Then line fifteen'),
        ('run', 'Now run it'), ('st1', 'Step one, attention'), ('st2', 'Step two, the shortcut'), ('st3', 'Step three, the small network'),
        ('relu', 'ReLU turns'), ('times', 'Times W two'), ('st4', 'Step four, the shortcut again'), ('recap', 'So the recap'),
        ('rc1', 'attention, then'), ('rc2', 'a small network'), ('rc3', 'each one adds'), ('teaser', 'But a block only')]
for kk, pp in seq_: A[kk] = W.at(pp)
flat = [A[k] for k, _ in seq_]
assert all(p < q for p, q in zip(flat, flat[1:])), [(k, round(A[k], 2)) for k, _ in seq_]
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-25-transformer-block.py')]
code = [[l, ''] for l in code if l != '']
assert len(code) == 15

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'x = r = (1, 1)', c='need')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'E: the 5 rows', c='need', hl=[2])
S.add(A['l3'], '', '', 'W k: swap', c='x', hl=[3])
S.add(A['l4'], '', '', 'W v: double the 2nd', c='ok', hl=[4])
S.add(A['l5'], '', '', 'W1: small network', c='seen', hl=[5])
S.add(A['l6'], '', '', 'W2: small network', c='seen', hl=[6])
S.add(A['l7'], '', '', 'x is r', c='need', hl=[7])
S.add(A['att'], '', '', 'attention, as in part 24', c='x', hl=[8, 9, 10, 11])
S.add(A['l8'], '', '', 'scores: x vs keys', c='x', hl=[8])
S.add(A['l9'], '', '', 'np.exp', c='x', hl=[9])
S.add(A['l10'], '', '', 'softmax weights', c='x', hl=[10])
S.add(A['l11'], '', '', 'w @ V: the mix', c='x', hl=[11])
S.add(A['l12'], '', '', 'shortcut: x + a', c='ok', hl=[12])
S.add(A['l13'], '', '', 'matrix, then ReLU', c='seen', hl=[13])
S.add(A['l14'], '', '', 'shortcut again', c='ok', hl=[14])
S.add(A['l15'], '', '', 'print x', c='x', hl=[15])
S.add(A['run'], '', '', 'run it', hl=[11])
S.add(A['st1'], '', '', 'step one: attention', c='x', hl=[11])
S.add(A['st2'], '', '', 'step two: shortcut', c='ok', hl=[12])
S.add(A['st3'], '', '', 'step three: small network', c='seen', hl=[13])
S.add(A['relu'], '', '', 'ReLU: negative -> 0', c='seen', hl=[13])
S.add(A['times'], '', '', 'h @ W2', c='seen', hl=[14])
S.add(A['st4'], '', '', 'step four: shortcut', c='ok', hl=[14])
S.add(A['recap'], '', '', 'the block', c='need')
S.add(A['teaser'], '', '', 'part 26: next token', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='block',
            series='ML, LINE BY LINE', part='PART 25', file='transformer_block.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'exp', 'sum', 'maximum', 'round', 'print', 'np'],
            code=code, cmCol=28, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Transformer block', sub='15 lines of NumPy, attention + network + shortcut'),
                    dict(t=A['recap'], text='Transformer block', sub='attention, network, each adds onto its input', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=[term], scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
