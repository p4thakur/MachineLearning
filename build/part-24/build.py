"""Build spec.json for ML, Line by Line - part 24 (self-attention with Q, K, V).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-24-self-attention.py) ----
words = ["low", "_", "low", "e", "r"]
E = np.array([[2, 0], [0, 1], [2, 0], [1, 2], [1, 1]])
Wq = np.array([[1, 0], [0, 1]])
Wk = np.array([[0, 1], [1, 0]])
Wv = np.array([[1, 0], [0, 2]])
Q, K, V = E @ Wq, E @ Wk, E @ Wv
s = Q[4] @ K[:4].T
e = np.exp(s)
w = e / e.sum()
out = w @ V[:4]
term = str(w.round(2)) + " " + str(out.round(2))
assert term == "[0.2  0.07 0.2  0.53] [1.32 2.28]", term
assert s.tolist() == [2, 1, 2, 3]
old = (w @ E[:4]).round(2)
assert old.tolist() == [1.32, 1.14]
v = dict(words=words, E=E.tolist(), Q=Q.tolist(), K=K.tolist(), V=V.tolist(), s=s.tolist(),
         w=[float(round(x, 2)) for x in w], out=[float(round(x, 2)) for x in out], old=[float(x) for x in old])

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq_ = [('task', 'Here is the task'), ('text5', 'Same five tokens'), ('roles', 'Now each token gets'),
        ('l1', 'Line one, import'), ('l2', 'Line two, np'), ('l3', 'Line three, W'), ('l4', 'Line four, W'), ('l5', 'Line five, W'),
        ('l6', 'Line six, E'), ('l7', 'Line seven, s'), ('l8', 'Line eight, e'), ('l9', 'Line nine, w'), ('l10', 'Line ten, out'),
        ('l11', 'Line eleven prints'), ('run', 'Now run it'), ('step1', 'Step one. The keys'), ('k0', 'Low, two, zero, swapped'),
        ('k1', 'Underscore becomes'), ('k3', 'E, one, two, becomes'), ('qr', 'The query of r'), ('sc', 'So the scores are'),
        ('soft', 'Next, softmax'), ('w0', 'The weights are zero point two'), ('w1', 'zero point zero seven'),
        ('w3', 'and zero point five three'), ('mix', 'Last, the mix'), ('vals', 'The values are two'), ('wv', 'Weights times values'),
        ('last', 'Last time the answer'), ('same', 'Same attention'), ('recap', 'So the recap'),
        ('rc1', 'a query is matched'), ('rc2', 'the weights mix'), ('teaser', 'But one r')]
for kk, pp in seq_: A[kk] = W.at(pp)
flat = [A[k] for k, _ in seq_]
assert all(x < y for x, y in zip(flat, flat[1:])), [(k, round(A[k], 2)) for k, _ in seq_]
A['w2'] = (A['w1'] + A['w3']) / 2
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-24-self-attention.py')]
code = [[l, ''] for l in code if l != '']
assert len(code) == 11

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'text: 5 tokens', c='need')
S.add(A['roles'], '', '', 'query, key, value', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'E: same 5 rows', c='need', hl=[2])
S.add(A['l3'], '', '', 'W q: identity', c='need', hl=[3])
S.add(A['l4'], '', '', 'W k: swap', c='x', hl=[4])
S.add(A['l5'], '', '', 'W v: double the 2nd', c='ok', hl=[5])
S.add(A['l6'], '', '', 'Q, K, V: table @ matrix', c='ok', hl=[6])
S.add(A['l7'], '', '', 'query of r vs every key', c='need', hl=[7])
S.add(A['l8'], '', '', 'np.exp: all positive', c='x', hl=[8])
S.add(A['l9'], '', '', 'softmax: weights add to 1', c='need', hl=[9])
S.add(A['l10'], '', '', 'w @ V: mix the values', c='ok', hl=[10])
S.add(A['l11'], '', '', 'print weights and mix', c='x', hl=[11])
S.add(A['run'], '', '', 'run it', hl=[6])
S.add(A['step1'], '', '', 'step one: the keys', c='x', hl=[6])
S.add(A['qr'], '', '', 'scores: Q[4] vs keys', c='need', hl=[7])
S.add(A['soft'], '', '', 'next, softmax', c='ok', hl=[8, 9])
S.add(A['mix'], '', '', 'last, mix the values', c='x', hl=[10])
S.add(A['last'], '', '', 'part 23 mixed E: 1.14', c='bad', hl=[10])
S.add(A['recap'], '', '', 'query, key, value', c='need')
S.add(A['rc1'], '', '', 'query vs keys: weights', c='x', hl=[7, 9])
S.add(A['rc2'], '', '', 'weights mix the values', c='ok', hl=[10])
S.add(A['teaser'], '', '', 'part 25: transformer block', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='selfattn',
            series='ML, LINE BY LINE', part='PART 24', file='self_attention.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'exp', 'sum', 'round', 'print', 'np'],
            code=code, cmCol=28, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Self-attention', sub='11 lines of NumPy, query, key, value'),
                    dict(t=A['recap'], text='Self-attention', sub='query matches keys, weights mix values', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=[term], scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
