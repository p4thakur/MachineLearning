"""Build spec.json for ML, Line by Line - part 16 (training the tiny network on XOR).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, re, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-16-training-xor.py), recording a trace ----
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); t = np.array([0., 1., 1., 0.])
W1 = np.ones((2, 2)); b1 = np.array([0., -1.]); W2 = np.array([3., -2.])
trL, trY = [], []
snap = {}
for i in range(101):
    s = X @ W1 + b1; h = np.maximum(0, s); y = h @ W2; dy = y - t
    trL.append(float((dy ** 2).mean())); trY.append([float(q) for q in y])
    if i == 0: s0, y0, dy0, g0 = s.copy(), y.copy(), dy.copy(), (s > 0)
    ds = np.outer(dy, W2) * (s > 0)
    if i == 0: ds0 = ds.copy()
    W1 -= 0.02 * X.T @ ds; b1 -= 0.02 * ds.sum(axis=0); W2 -= 0.02 * h.T @ dy
    if i == 0: snap = dict(W1n=W1.tolist(), b1n=b1.tolist(), W2n=W2.tolist())
assert y0.tolist() == [0, 3, 3, 4] and dy0.tolist() == [0, 2, 2, 4] and trL[0] == 6
assert round(trL[1], 2) == 0.94 and round(trL[10], 2) == 0.04 and trL[50] < 0.01
assert ds0.tolist() == [[0, 0], [6, 0], [6, 0], [12, -8]] or ds0.tolist() == [[0, -0.0], [6, -0.0], [6, -0.0], [12, -8]]
assert np.allclose(snap['W1n'], [[.64, 1.16], [.64, 1.16]]) and np.allclose(snap['W2n'], [2.76, -2.08]) and np.allclose(snap['b1n'], [-.48, -.84])
assert np.round(np.array(trY[99]), 2).tolist() == [0, 1, 1, 0]
term = [str(np.round(np.array(trY[99]) + 0.0, 2))]
assert term == ['[0. 1. 1. 0.]'], term
v = dict(y0=y0.tolist(), y1=trY[1], dy=[int(q) for q in dy0], loss0=6, gates=g0.tolist(), ds=[[int(abs(q)) * (1 if q >= 0 else -1) for q in r] for r in ds0], **snap)

# ---- times from the voiceover ----
W = Words(words_path)
def word_after(word, t):
    for w, tt in W.words:
        if tt >= t and re.sub(r'[^a-z]', '', w.lower()) == word: return tt
    raise ValueError(word)
A = {}
seq = [('task', 'Here is the task'), ('l1', 'Line one, import'), ('l2', 'Line two, x'), ('l3', 'Line three, t'), ('tgt', 'T is for target'),
       ('l4', 'Line four, W'), ('l5', 'Line five, b'), ('l6', 'Line six, W'), ('same', 'Same start as part'), ('l7', 'Line seven is the new part'),
       ('hundred', 'Everything indented'), ('allTrain', 'That is all training'), ('l8', 'Line eight, s'), ('l9', 'Line nine, h'), ('l10', 'Line ten, y'),
       ('fwd', 'The forward pass, now'), ('l11', 'Line eleven, d y'), ('oneErr', 'One error for every row'), ('l12', 'Line twelve, d s'),
       ('blameGate', 'That is blame through'), ('l13', 'Line thirteen'), ('atSign', 'The at sign adds'), ('l14', 'Line fourteen'),
       ('addsRows', 'That adds the rows too'), ('l15', 'Line fifteen'), ('l16', 'Line sixteen'), ('run', 'Now run it'), ('first', 'The first pass'),
       ('yIs', 'Y is zero'), ('ans', 'The answers should be'), ('dyIs', 'So d y is zero'), ('lossAvg', 'The loss is the average'),
       ('gates', 'The gates'), ('row1', 'Row one has'), ('rows23', 'Rows two and three'), ('row4', 'Row four opens'), ('dsIs', 'So d s is zero'),
       ('addup', 'Add up the blame'), ('w1b', 'W one becomes'), ('w2b', 'W two becomes'), ('lossfalls', 'The loss falls from six'),
       ('letrun', 'Now let it run'), ('step10', 'At step ten'), ('step50', 'At step fifty'), ('step100', 'After one hundred steps'),
       ('learned', 'The network has learned'), ('recap', 'So the recap'), ('r1', 'of forward pass'), ('r2', 'error, blame'), ('r3', 'blame, and a small'),
       ('r4', 'a small step'), ('r5', 'a hundred times'), ('teaser', 'In part seventeen')]
for k, p in seq: A[k] = W.at(p)
# per-row y values spoken: "Y is zero, three, three, four"
ys = [A['yIs'] + .35]
for w in ('three', 'three', 'four'): ys.append(word_after(w, ys[-1] + .05))
A['yShow'] = [ys[0], ys[1] + .1, ys[2] + .1, ys[3] + .1]
A['afterStep'] = A['lossfalls']
A['finalShow'] = word_after('zero', A['step100'] + .3) + .5
A['r2'] = max(A['r2'], A['r1'] + .5); A['r3'] = max(A['r3'], A['r2'] + .5)
for a, b in [('l1', 'l2'), ('l12', 'l13'), ('yShow', 'ans'), ('gates', 'addup'), ('addup', 'w1b'), ('w1b', 'letrun'), ('letrun', 'step10'), ('step10', 'step50'), ('step50', 'step100'),
             ('r1', 'r2'), ('r2', 'r3'), ('r3', 'r4'), ('r4', 'r5'), ('row1', 'rows23'), ('rows23', 'row4')] if False else [('l1', 'l2'), ('l12', 'l13'), ('gates', 'addup'), ('addup', 'w1b'), ('w1b', 'letrun'), ('letrun', 'step10'), ('step10', 'step50'), ('step50', 'step100'), ('r1', 'r2'), ('r2', 'r3'), ('r3', 'r4'), ('r4', 'r5'), ('row1', 'rows23'), ('rows23', 'row4')]:
    assert A[a] < A[b], (a, b, A[a], A[b])
A['dsIs'] = A['dsIs']
# step counter vs time: (time, step)
seg = [[A['letrun'], 0], [A['step10'] - .6, 2], [A['step10'] + .3, 10], [A['step10'] + 1.2, 12], [A['step50'] + .3, 50], [A['step100'] - .8, 80], [A['step100'] + .3, 100], [duration + 1, 100]]
for i in range(len(seg) - 1): assert seg[i][0] < seg[i + 1][0], seg
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-16-training-xor.py')]
code = [[l, ""] for l in code if l != '']
assert len(code) == 16

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'four XOR rows, four right answers', c='need')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'x: the four XOR rows', c='x', hl=[2])
S.add(A['l3'], '', '', 't: the four targets', c='ok', hl=[3])
S.add(A['l4'], '', '', 'W1: inputs to hidden', c='x', hl=[4])
S.add(A['l5'], '', '', 'b1: a bias per hidden neuron', c='need', hl=[5])
S.add(A['l6'], '', '', 'W2: hidden to output', c='seen', hl=[6])
S.add(A['same'], '', '', 'same start as part 15', c='ok', hl=[4, 5, 6])
S.add(A['l7'], '', '', 'the new part: a loop, 100 times', c='bad', hl=[7])
S.add(A['hundred'], '', '', 'everything indented runs 100 times', c='bad', hl=[7, 8, 9, 10, 11, 12, 13, 14, 15])
S.add(A['allTrain'], '', '', 'that is all training is', c='need', hl=[7])
S.add(A['l8'], '', '', 's = x @ W1 + b1', c='x', hl=[8])
S.add(A['l9'], '', '', 'relu: keep positive, cut the rest', c='ok', hl=[9])
S.add(A['l10'], '', '', 'y = h @ W2', c='seen', hl=[10])
S.add(A['fwd'], '', '', 'forward pass, all four rows at once', c='ok', hl=[8, 9, 10])
S.add(A['l11'], '', '', 'd y: one error per row', c='bad', hl=[11])
S.add(A['l12'], '', '', 'd s: blame through the gate', c='bad', hl=[12])
S.add(A['blameGate'], '', '', 's > 0: closed gate, no blame', c='need', hl=[12])
S.add(A['l13'], '', '', 'W1 -= 0.02 * x.T @ d s', c='ok', hl=[13])
S.add(A['atSign'], '', '', '@ adds up all four rows', c='x', hl=[13])
S.add(A['l14'], '', '', 'b1 -= 0.02 * d s.sum(axis=0)', c='ok', hl=[14])
S.add(A['l15'], '', '', 'W2 -= 0.02 * h.T @ d y', c='ok', hl=[15])
S.add(A['l16'], '', '', 'print y, rounded', c='ok', hl=[16])
S.add(A['run'], '', '', 'run it: the first pass', hl=[8, 9, 10])
S.add(A['yIs'], '', '', 'y = 0, 3, 3, 4', c='seen', hl=[10])
S.add(A['ans'], '', '', 'should be 0, 1, 1, 0', c='ok', hl=[3])
S.add(A['dyIs'], '', '', 'd y = 0, 2, 2, 4', c='bad', hl=[11])
S.add(A['lossAvg'], '', '', 'loss = mean of squares = 6', c='bad', hl=[11])
S.add(A['gates'], '', '', 'the gates, row by row', c='need', hl=[12])
S.add(A['dsIs'], '', '', 'd s: 0, 6, 6, 12 and 0, 0, 0, -8', c='bad', hl=[12])
S.add(A['addup'], '', '', 'add up the blame', c='ok', hl=[13, 14, 15])
S.add(A['w1b'], '', '', 'W1: 0.64 and 1.16', c='ok', hl=[13])
S.add(A['w2b'], '', '', 'W2: 2.76 and -2.08', c='ok', hl=[15])
S.add(A['lossfalls'], '', '', 'loss 6 -> 0.94 in one step', c='ok', hl=[11])
S.add(A['letrun'], '', '', 'now let it run: 100 steps', c='need', hl=[7])
S.add(A['step10'], '', '', 'step 10: loss 0.04', c='ok', hl=[7])
S.add(A['step50'], '', '', 'step 50: loss below 0.01', c='ok', hl=[7])
S.add(A['step100'], '', '', 'step 100: y = 0, 1, 1, 0', c='ok', hl=[16])
S.add(A['learned'], '', '', 'XOR learned, nobody told it how', c='ok', hl=[16])
S.add(A['recap'], '', '', 'forward, error, blame, step', c='need')
S.add(A['r1'], '', '', 'forward pass', c='x', hl=[8, 9, 10])
S.add(A['r2'], '', '', 'the error', c='bad', hl=[11])
S.add(A['r3'], '', '', 'the blame', c='bad', hl=[12])
S.add(A['r4'], '', '', 'a small step', c='ok', hl=[13, 14, 15])
S.add(A['r5'], '', '', 'a hundred times', c='need', hl=[7])
S.add(A['teaser'], '', '', 'part 17: softmax', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='train',
            series='ML, LINE BY LINE', part='PART 16', file='train_xor.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'maximum', 'outer', 'ones', 'sum', 'round', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Training on XOR', sub='16 lines of NumPy, a network teaches itself'),
                    dict(t=A['recap'], text='Training on XOR', sub='forward, error, blame, step', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, tr=dict(loss=trL, y=trY), seg=seg, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
