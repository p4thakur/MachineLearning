"""Build spec.json for ML, Line by Line - part 23 (attention).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-23-attention.py) ----
words = ["low", "_", "low", "e", "r"]
E = np.array([[2, 0], [0, 1], [2, 0], [1, 2], [1, 1]])
q = E[4]
X = E[:4]
s = X @ q
e = np.exp(s)
w = e / e.sum()
out = w @ X
term = str(w.round(2)) + " " + str(out.round(2))
assert term == "[0.2  0.07 0.2  0.53] [1.32 1.14]", term
assert s.tolist() == [2, 1, 2, 3]
v = dict(words=words, E=E.tolist(), s=s.tolist(), e=[float(x) for x in e], esum=float(e.sum()),
         w=[float(round(x, 2)) for x in w], out=[float(round(x, 2)) for x in out])

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq_ = [('task', 'Here is the task'), ('text5', 'Our text is five'), ('last', 'Last time'), ('trick', 'The trick: give'),
        ('l1', 'Line one, import'), ('l2', 'Line two, words'), ('l3', 'Line three, np'), ('l4', 'Line four, q'), ('qry', 'We call it the query'),
        ('l5', 'Line five, X'), ('l6', 'Line six, s'), ('l7', 'Line seven, e'), ('l8', 'Line eight, w'), ('l9', 'Line nine, out'),
        ('l10', 'Line ten prints'), ('run', 'Now run it'), ('step1', 'Step one. The scores'), ('sc0', 'Low, two times one'),
        ('sc1', 'Underscore is zero plus'), ('sc2', 'Low again is two'), ('sc3', 'E is one plus two'), ('soft', 'Next, softmax'),
        ('ex0', 'The exponentials are'), ('ex1', 'two point seven'), ('ex3', 'and twenty point one'), ('tot', 'Their total'),
        ('w0', 'So the weights are zero point two'), ('w1', 'zero point zero seven'), ('w3', 'and zero point five three'),
        ('most', 'Most of the attention'), ('mix', 'Last, the mix'), ('blend', 'The new r is mostly'), ('recap', 'So the recap'),
        ('rc1', 'attention scores each'), ('rc2', 'turns the scores into weights'), ('rc3', 'mixes the words'), ('teaser', 'But here the same')]
for kk, pp in seq_: A[kk] = W.at(pp)
flat = [A[k] for k, _ in seq_]
assert all(x < y for x, y in zip(flat, flat[1:])), [(k, round(A[k], 2)) for k, _ in seq_]
A['ex2'] = (A['ex1'] + A['ex3']) / 2
A['w2'] = (A['w1'] + A['w3']) / 2
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-23-attention.py')]
code = [[l, ''] for l in code if l != '']
assert len(code) == 10

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'text: 5 tokens', c='need')
S.add(A['last'], '', '', 'bigram: one token back', c='bad')
S.add(A['trick'], '', '', 'score words by how they line up', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'words: 5 tokens', c='need', hl=[2])
S.add(A['l3'], '', '', 'E: 2 numbers per token', c='ok', hl=[3])
S.add(A['l4'], '', '', 'q: the vector of r', c='x', hl=[4])
S.add(A['l5'], '', '', 'X: the 4 words before', c='need', hl=[5])
S.add(A['l6'], '', '', '@: one dot product per word', c='ok', hl=[6])
S.add(A['l7'], '', '', 'np.exp: all positive', c='x', hl=[7])
S.add(A['l8'], '', '', 'softmax: weights add to 1', c='need', hl=[8])
S.add(A['l9'], '', '', 'w @ X: mix the rows', c='ok', hl=[9])
S.add(A['l10'], '', '', 'print weights and mix', c='x', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[6])
S.add(A['step1'], '', '', 'step one: the scores', c='need', hl=[6])
S.add(A['soft'], '', '', 'next, softmax', c='ok', hl=[7, 8])
S.add(A['mix'], '', '', 'last, the mix', c='x', hl=[9])
S.add(A['recap'], '', '', 'score, softmax, mix', c='need')
S.add(A['rc1'], '', '', 'score with a dot product', c='x', hl=[6])
S.add(A['rc2'], '', '', 'softmax into weights', c='need', hl=[7, 8])
S.add(A['rc3'], '', '', 'mix by the weights', c='ok', hl=[9])
S.add(A['teaser'], '', '', 'part 24: self-attention', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='attention',
            series='ML, LINE BY LINE', part='PART 23', file='attention.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'exp', 'sum', 'round', 'print', 'np'],
            code=code, cmCol=28, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Attention', sub='10 lines of NumPy, one word looks at the others'),
                    dict(t=A['recap'], text='Attention', sub='score, softmax, mix', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=[term], scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
