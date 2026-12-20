"""Build spec.json for ML, Line by Line - part 15 (backpropagation on the tiny network).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, re, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-15-backpropagation.py) ----
x = np.array([0, 1]); W1 = np.ones((2, 2)); b1 = np.array([0., -1.]); W2 = np.array([3., -2.])
s = x @ W1 + b1; h = np.maximum(0, s); y = h @ W2
dy = y - 1; dh = dy * W2; ds = dh * (s > 0)
W1n = W1 - 0.05 * np.outer(x, ds); b1n = b1 - 0.05 * ds; W2n = W2 - 0.05 * dy * h
s2 = x @ W1n + b1n; h2 = np.maximum(0, s2); y2 = float(h2 @ W2n)
assert s.tolist() == [1, 0] and y == 3 and dy == 2 and dh.tolist() == [6, -4] and ds.tolist() == [6, 0]
assert np.allclose(W1n, [[1, 1], [.7, 1]]) and np.allclose(b1n, [-.3, -1]) and np.allclose(W2n, [2.9, -2])
assert round(y2, 2) == 1.16
term = [str(y), str(round(y2, 2))]
assert term == ['3.0', '1.16']
v = dict(x=x.tolist(), s=s.tolist(), h=h.tolist(), y=int(y), dy=int(dy), dh=dh.astype(int).tolist(), ds=ds.astype(int).tolist(),
         s2=[round(float(q), 2) for q in s2], h2=[round(float(q), 2) for q in h2], y2=round(y2, 2))

# ---- times from the voiceover ----
W = Words(words_path)
def word_after(word, t):
    for w, tt in W.words:
        if tt >= t and re.sub(r'[^a-z]', '', w.lower()) == word: return tt
    raise ValueError(word)
A = {}
seq = [('task', 'Here is the task'), ('l1', 'Line one, import'), ('l2', 'Line two, x'), ('l3', 'Line three, W'), ('l4', 'Line four, b'),
       ('l5', 'Line five, W'), ('big', 'The three is much'), ('l6', 'Line six, s'), ('l7', 'Line seven, h'), ('l8', 'Line eight, y'),
       ('fwd', 'That is the forward pass'), ('l9', 'Line nine, d y'), ('blame', 'where the blame starts'),
       ('l10', 'Line ten, d h'), ('heavy', 'A heavier weight'), ('l11', 'Line eleven, d s'), ('gate', 'This is the R E L U gate'),
       ('cutoff', 'If a neuron was cut'), ('l12', 'Line twelve, W'), ('outer', 'Np dot outer multiplies'), ('l13', 'Line thirteen'),
       ('l14', 'Line fourteen'), ('l15', 'Line fifteen'), ('l16', 'Line sixteen'), ('run', 'Now run it'),
       ('sShow', 'S is one and zero'), ('hShow', 'so h is one and zero'), ('yThen', 'Then y is one times three'),
       ('dyT', 'so d y is two'), ('bk', 'Now backwards'), ('dh0', 'D h is two times three'), ('dh1', 'and two times minus two'),
       ('gateNow', 'Now the gate'), ('gateT', 'S greater than zero gives true'), ('gateF', 'and false'), ('second', 'The second neuron was cut off'),
       ('dsT', 'D s is six'), ('steps', 'Now the steps'), ('stepW1', 'The weight from the second switch'), ('stepB1', 'The bias of the first'),
       ('stepW2', 'And W two goes'), ('again', 'Run the forward pass again'), ('yNow', 'Y is now one point one six'), ('before', 'Before, y was three'),
       ('recap', 'So the recap'), ('r1', 'takes the error at the output'), ('r2', 'passes it back through each weight'), ('r3', 'stops it at every closed gate'),
       ('r4', 'turns it into a small step'), ('teaser', 'In part sixteen')]
for k, p in seq: A[k] = W.at(p)
A['yShow'] = word_after('three', A['yThen'])
A['y2Show'] = word_after('one', A['yNow'] + .1) + .2
A['dy'] = A['dyT'] + .4
A['bk1'] = A['dh0'] - .3; A['bk2'] = A['dsT'] - .3
A['ds0'] = word_after('six', A['dsT']); A['ds1'] = word_after('zero', A['ds0'])
A['dh0'] = word_after('six', A['dh0']); A['dh1'] = word_after('four', A['dh1'])
A['gateNote'] = A['second']; A['stepNote'] = A['steps']
for k in ('stepW1', 'stepB1', 'stepW2'): A[k] = A[k] + 1.2 if k == 'stepW1' else A[k] + .8
for a, b in [('l1', 'l2'), ('l12', 'l13'), ('yShow', 'dyT'), ('dh0', 'dh1'), ('dh1', 'gateNow'), ('gateT', 'gateF'), ('gateF', 'ds0'), ('ds0', 'ds1'), ('stepW1', 'stepB1'), ('stepB1', 'stepW2'), ('stepW2', 'again'), ('again', 'y2Show'), ('y2Show', 'before'), ('r1', 'r2'), ('r2', 'r3'), ('r3', 'r4')]:
    assert A[a] < A[b], (a, b, A[a], A[b])
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-15-backpropagation.py')]
code = [[l, ""] for l in code if l != '']
assert len(code) == 16

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'one example, one right answer', c='need')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'x: the switches 0 and 1', c='x', hl=[2])
S.add(A['l3'], '', '', 'W1: inputs to hidden', c='x', hl=[3])
S.add(A['l4'], '', '', 'b1: a bias per hidden neuron', c='need', hl=[4])
S.add(A['l5'], '', '', 'W2: hidden to output', c='seen', hl=[5])
S.add(A['big'], '', '', 'the 3 is much too big', c='bad', hl=[5])
S.add(A['l6'], '', '', 's = x @ W1 + b1', c='x', hl=[6])
S.add(A['l7'], '', '', 'relu: keep positive, cut the rest', c='ok', hl=[7])
S.add(A['l8'], '', '', 'y = h @ W2', c='seen', hl=[8])
S.add(A['fwd'], '', '', 'the forward pass from part 14', c='ok', hl=[6, 7, 8])
S.add(A['l9'], '', '', 'd y: the error at the output', c='bad', hl=[9])
S.add(A['blame'], '', '', 'the blame starts here', c='bad', hl=[9])
S.add(A['l10'], '', '', 'd h: blame flows back', c='bad', hl=[10])
S.add(A['heavy'], '', '', 'heavier weight, more blame', c='bad', hl=[10])
S.add(A['l11'], '', '', 'd s: the relu gate', c='need', hl=[11])
S.add(A['gate'], '', '', 's > 0: open or closed', c='need', hl=[11])
S.add(A['cutoff'], '', '', 'cut off forward, no blame back', c='bad', hl=[11])
S.add(A['l12'], '', '', 'W1 -= 0.05 * blame', c='ok', hl=[12])
S.add(A['outer'], '', '', 'np.outer: every input x every blame', c='x', hl=[12])
S.add(A['l13'], '', '', 'same step for b1', c='ok', hl=[13])
S.add(A['l14'], '', '', 'same step for W2: d y * h', c='ok', hl=[14])
S.add(A['l15'], '', '', 'print y', c='ok', hl=[15])
S.add(A['l16'], '', '', 'print the new answer', c='ok', hl=[16])
S.add(A['run'], '', '', 'run it', hl=[6])
S.add(A['sShow'], '', '', 's = 1 and 0', c='need', hl=[6])
S.add(A['hShow'], '', '', 'h = 1 and 0', c='ok', hl=[7])
S.add(A['yThen'], '', '', 'y = 1*3 + 0*(-2) = 3', c='seen', hl=[8])
S.add(A['dyT'], '', '', 'd y = 3 - 1 = 2', c='bad', hl=[9])
S.add(A['bk'], '', '', 'now backwards', c='bad', hl=[10])
S.add(A['dh0'], '', '', 'd h = 2*3 = 6', c='bad', hl=[10])
S.add(A['dh1'], '', '', 'd h = 2*(-2) = -4', c='bad', hl=[10])
S.add(A['gateNow'], '', '', 'now the gate', c='need', hl=[11])
S.add(A['gateT'], '', '', 's > 0: true, false', c='need', hl=[11])
S.add(A['second'], '', '', 'second neuron cut off: blame stopped', c='bad', hl=[11])
S.add(A['dsT'], '', '', 'd s = 6 and 0', c='bad', hl=[11])
S.add(A['steps'], '', '', 'now the steps', c='ok', hl=[12])
S.add(A['stepW1'], '', '', 'W1: 1 -> 0.7 (6 * 0.05 = 0.3)', c='ok', hl=[12])
S.add(A['stepB1'], '', '', 'b1: 0 -> -0.3', c='ok', hl=[13])
S.add(A['stepW2'], '', '', 'W2: 3 -> 2.9', c='ok', hl=[14])
S.add(A['again'], '', '', 'forward pass again', c='x', hl=[6, 7, 8])
S.add(A['yNow'], '', '', 'y is now 1.16', c='ok', hl=[16])
S.add(A['before'], '', '', 'before 3, now 1.16: closer to 1', c='ok', hl=[15, 16])
S.add(A['recap'], '', '', 'error, blame, gates, step', c='need', hl=[9, 10, 11, 12])
S.add(A['r1'], '', '', 'the error at the output', c='bad', hl=[9])
S.add(A['r2'], '', '', 'passed back through each weight', c='bad', hl=[10])
S.add(A['r3'], '', '', 'stopped at closed gates', c='need', hl=[11])
S.add(A['r4'], '', '', 'a small step for every weight', c='ok', hl=[12, 13, 14])
S.add(A['teaser'], '', '', 'part 16: training', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='backprop',
            series='ML, LINE BY LINE', part='PART 15', file='backprop.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'maximum', 'outer', 'round', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Backpropagation', sub='16 lines of NumPy, blame flows backwards'),
                    dict(t=A['recap'], text='Backpropagation', sub='error, blame, gate, step', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
