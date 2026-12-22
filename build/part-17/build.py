"""Build spec.json for ML, Line by Line - part 17 (softmax).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, re, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-17-softmax.py) ----
z = np.array([2., 1., 0.]); e = np.exp(z); p = e / e.sum()
big = np.array([1002., 1001., 1000.]); e2 = np.exp(big - big.max())
term = [f'{np.round(p, 2)} {p.sum()}', ['cat', 'dog', 'bird'][p.argmax()], str(np.round(e2 / e2.sum(), 2))]
assert term == ['[0.67 0.24 0.09] 1.0', 'cat', '[0.67 0.24 0.09]'], term
assert np.round(e, 2).tolist() == [7.39, 2.72, 1.0] and round(e.sum(), 2) == 11.11
v = dict(z=z.tolist(), e=e.tolist(), esum=float(e.sum()), p=p.tolist())

# ---- times from the voiceover ----
W = Words(words_path)
def word_after(word, t):
    for w, tt in W.words:
        if tt >= t and re.sub(r'[^a-z]', '', w.lower()) == word: return tt
    raise ValueError(word)
A = {}
seq = [('task', 'Here is the task'), ('scoresShow', 'The scores are two'), ('addThree', 'they add to three'), ('softmaxName', 'That way is called'),
       ('l1', 'Line one, import'), ('l2', 'Line two, names'), ('l3', 'Line three, z'), ('three', 'The three scores'),
       ('l4', 'Line four, e'), ('expSays', 'Exp raises'), ('pos', 'That makes every score positive'), ('l5', 'Line five, p'),
       ('divTotal', 'Dividing by the total'), ('twoLines', 'That is softmax, two lines'), ('l6', 'Line six prints'), ('l7', 'Line seven prints'),
       ('argmax', 'Argmax is the position'), ('l8', 'Lines eight, nine'), ('big', 'With big scores'), ('inf', 'gives infinity'),
       ('sub', 'So line nine subtracts'), ('run', 'Now run it'), ('exp2', 'Exp of two'), ('exp1', 'Exp of one'), ('exp0', 'Exp of zero'),
       ('total', 'The total is'), ('divide', 'Divide each by the total'), ('cat', 'Cat is zero'), ('dog', 'Dog is zero'), ('bird', 'Bird is zero'),
       ('addOne', 'They add to one'), ('printCat', 'prints cat'), ('bird9', 'Even the bird'), ('same', 'The big scores give'),
       ('recap', 'So the recap'), ('r1', 'is exp'), ('r2', 'then divide'), ('r3', 'chances that add'), ('teaser', 'In part eighteen')]
for k, pp in seq: A[k] = W.at(pp)
A['zt'] = [A['scoresShow'] + .25, word_after('one', A['scoresShow'] + .3), word_after('zero', A['scoresShow'] + .3)]
A['zt'] = [A['zt'][0], A['zt'][1] - .1, A['zt'][2] - .1]
A['ex'] = [A['exp2'] + .6, A['exp1'] + .6, A['exp0'] + .5]
A['pv'] = [A['cat'] + .7, A['dog'] + .7, A['bird'] + .7]
order = ['task', 'scoresShow', 'addThree', 'softmaxName', 'l1', 'l2', 'l3', 'three', 'l4', 'expSays', 'pos', 'l5', 'divTotal', 'twoLines', 'l6', 'l7', 'argmax', 'l8',
         'big', 'inf', 'sub', 'run', 'exp2', 'exp1', 'exp0', 'total', 'divide', 'cat', 'dog', 'bird', 'addOne', 'printCat', 'bird9', 'same', 'recap', 'r1', 'r2', 'r3', 'teaser']
for a_, b_ in zip(order, order[1:]): assert A[a_] < A[b_], (a_, b_, A[a_], A[b_])
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-17-softmax.py')]
code = [[l, ""] for l in code if l != '']
assert len(code) == 10

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'a network gives a score per class', c='need')
S.add(A['scoresShow'], '', '', 'scores: 2, 1, 0', c='x')
S.add(A['addThree'], '', '', 'they add to 3, not 1', c='bad')
S.add(A['softmaxName'], '', '', 'softmax: scores to chances', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'names: a list of class names', c='x', hl=[2])
S.add(A['l3'], '', '', 'z: the three scores', c='ok', hl=[3])
S.add(A['l4'], '', '', 'np.exp raises e to each score', c='need', hl=[4])
S.add(A['pos'], '', '', 'positive, and big scores count most', c='need', hl=[4])
S.add(A['l5'], '', '', 'divide by the total', c='x', hl=[5])
S.add(A['twoLines'], '', '', 'softmax = exp, then divide', c='ok', hl=[4, 5])
S.add(A['l6'], '', '', 'print p, rounded, and p.sum()', c='ok', hl=[6])
S.add(A['l7'], '', '', 'argmax: position of the biggest', c='seen', hl=[7])
S.add(A['l8'], '', '', 'a trick for big scores', c='bad', hl=[8, 9, 10])
S.add(A['big'], '', '', 'np.exp(1002) is inf, inf/inf is nan', c='bad', hl=[8])
S.add(A['sub'], '', '', 'subtract the biggest score first', c='ok', hl=[9])
S.add(A['run'], '', '', 'run it', hl=[4])
S.add(A['exp2'], '', '', 'exp: 7.39, 2.72, 1', c='need', hl=[4])
S.add(A['total'], '', '', 'total = 11.11', c='need', hl=[5])
S.add(A['divide'], '', '', 'p = 0.67, 0.24, 0.09', c='ok', hl=[5])
S.add(A['addOne'], '', '', 'they add to one', c='ok', hl=[6])
S.add(A['printCat'], '', '', 'the program prints cat', c='ok', hl=[7])
S.add(A['bird9'], '', '', 'even bird, score 0, gets 9%', c='seen', hl=[6])
S.add(A['same'], '', '', 'big scores: the very same chances', c='ok', hl=[10])
S.add(A['recap'], '', '', 'exp, divide, sum to one', c='need')
S.add(A['r1'], '', '', 'np.exp', c='need', hl=[4])
S.add(A['r2'], '', '', 'divide by the sum', c='x', hl=[5])
S.add(A['r3'], '', '', 'chances that add to one', c='ok', hl=[6])
S.add(A['teaser'], '', '', 'part 18: mini-batches', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='softmax',
            series='ML, LINE BY LINE', part='PART 17', file='softmax.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'exp', 'sum', 'max', 'argmax', 'round', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Softmax', sub='10 lines of NumPy, scores become chances'),
                    dict(t=A['recap'], text='Softmax', sub='exp, then divide by the sum', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
