"""Build spec.json for ML, Line by Line - part 18 (mini-batches and SGD).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-18-mini-batches.py) ----
X = np.arange(8.) / 4; y = 2 * X + 1
res = {}
for bs in (8, 2):
    rng = np.random.default_rng(0); w = b = 0.; L = []; first = None
    for epoch in range(5):
        order = rng.permutation(8)
        for i in range(0, 8, bs):
            k = order[i:i + bs]; err = w * X[k] + b - y[k]
            gw, gb = (err * X[k]).mean(), err.mean()
            if bs == 2 and first is None: first = dict(k=k.tolist(), err=err.tolist(), w1=w - .1 * gw, b1=b - .1 * gb)
            w -= .1 * gw; b -= .1 * gb
        L.append(float(((w * X + b - y) ** 2).mean()))
    res[bs] = dict(w=float(w), b=float(b), L=L, out=f'{bs} {np.round(L[-1], 2)}')
assert [res[8]['out'], res[2]['out']] == ['8 1.1', '2 0.04'], res
assert first['k'] == [2, 4] and first['err'] == [-2, -3] and round(first['w1'], 2) == .2 and round(first['b1'], 2) == .25
loss0 = float((y ** 2).mean()); assert round(loss0, 2) == 8.88
v = dict(X=X.tolist(), y=y.tolist(), first=first['k'], err=[int(e) for e in first['err']], w1=.2, b1=.25, loss0=loss0,
         lf=res[8]['L'], lm=res[2]['L'], wm=res[2]['w'], bm=res[2]['b'], wf=res[8]['w'], bf=res[8]['b'])
term = [res[8]['out'], res[2]['out']]

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq = [('task', 'Here is the task'), ('until', 'Until now'), ('million', 'With a million'), ('sgdName', 'That is a mini-batch'),
       ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'), ('l4', 'Line four loops'), ('l5', 'Line five makes'),
       ('l6', 'line six starts'), ('l7', 'Line seven repeats'), ('l8', 'Line eight, order'), ('l9', 'Line nine steps'),
       ('l10', 'Line ten, k'), ('l11', 'Line eleven'), ('l12', 'Lines twelve and thirteen'), ('l14', 'Line fourteen prints'),
       ('run', 'Now run it'), ('shuffleIs', 'The shuffle starts'), ('errs', 'Their errors'), ('avgW', 'The average of'),
       ('avgB', 'The average E R R is'), ('step1', 'One step, and'), ('runBs2', 'One pass has four'), ('steps20', 'so five epochs take'),
       ('runBs8', 'Full batch takes'), ('printout', 'The printout'), ('out8', 'Batch size eight'), ('out2', 'Batch size two'),
       ('recap', 'So the recap'), ('r1', 'shuffle take'), ('r2', 'a few rows'), ('r3', 'step on their average'), ('r4', 'and many cheap'),
       ('teaser', 'In part nineteen')]
for kk, pp in seq: A[kk] = W.at(pp)
A['pick'] = A['l10']; A['step1End'] = A['step1'] + 3
order_ = [k for k, _ in seq]
for a_, b_ in zip(order_, order_[1:]): assert A[a_] < A[b_], (a_, b_, A[a_], A[b_])
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-18-mini-batches.py')]
code = [[l, ""] for l in code if l != '']
assert len(code) == 14

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', '8 points on y = 2x + 1', c='need')
S.add(A['until'], '', '', 'every step used all 8 rows', c='bad')
S.add(A['sgdName'], '', '', 'a mini-batch: 2 rows (SGD)', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: 8 numbers, 0 to 1.75', c='x', hl=[2])
S.add(A['l3'], '', '', 'y = 2X + 1', c='ok', hl=[3])
S.add(A['l4'], '', '', 'bs: batch size, 8 then 2', c='need', hl=[4])
S.add(A['l5'], '', '', 'a random number generator', c='seen', hl=[5])
S.add(A['l6'], '', '', 'w and b start at zero', c='ok', hl=[6])
S.add(A['l7'], '', '', 'an epoch = one pass over the data', c='need', hl=[7])
S.add(A['l8'], '', '', 'shuffle the row numbers', c='seen', hl=[8])
S.add(A['l9'], '', '', 'walk through the rows, bs at a time', c='x', hl=[9])
S.add(A['l10'], '', '', 'k: the rows of this batch', c='ok', hl=[10])
S.add(A['l11'], '', '', 'err on just those rows', c='bad', hl=[11])
S.add(A['l12'], '', '', 'step on the batch average', c='ok', hl=[12, 13])
S.add(A['l14'], '', '', 'print batch size and loss', c='ok', hl=[14])
S.add(A['run'], '', '', 'run it: bs = 2', hl=[4])
S.add(A['shuffleIs'], '', '', 'shuffle gives 2 4 3 6 5 0 1 7', c='seen', hl=[8])
S.add(A['errs'], '', '', 'rows 2, 4: err -2, -3', c='bad', hl=[11])
S.add(A['avgW'], '', '', 'w moves to 0.20', c='ok', hl=[12])
S.add(A['avgB'], '', '', 'b moves to 0.25', c='ok', hl=[13])
S.add(A['step1'], '', '', 'one step, only 2 rows touched', c='need', hl=[9, 10])
S.add(A['runBs2'], '', '', 'one pass = 4 steps', c='need', hl=[9])
S.add(A['steps20'], '', '', '5 epochs = 20 steps (vs 5)', c='ok', hl=[7])
S.add(A['runBs8'], '', '', 'full batch: only 5 steps', c='x', hl=[4])
S.add(A['printout'], '', '', 'the printout', hl=[14])
S.add(A['out8'], '', '', 'bs 8: loss 1.1', c='bad', hl=[14])
S.add(A['out2'], '', '', 'bs 2: loss 0.04', c='ok', hl=[14])
S.add(A['recap'], '', '', 'shuffle, batch, step on the average', c='need')
S.add(A['r1'], '', '', 'shuffle', c='seen', hl=[8])
S.add(A['r2'], '', '', 'a few rows', c='x', hl=[10])
S.add(A['r3'], '', '', 'step on their average', c='need', hl=[12, 13])
S.add(A['r4'], '', '', 'many cheap steps win', c='ok', hl=[4])
S.add(A['teaser'], '', '', 'part 19: momentum and Adam', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='minibatch',
            series='ML, LINE BY LINE', part='PART 18', file='minibatch.py', lang='python', handle='p4prateek.tech',
            fns=['arange', 'default_rng', 'permutation', 'range', 'mean', 'round', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Mini-batches', sub='14 lines of NumPy, SGD from scratch'),
                    dict(t=A['recap'], text='Mini-batches', sub='many cheap steps beat a few big ones', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
