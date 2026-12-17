"""Build spec.json for ML, Line by Line - part 12 (perceptron).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run ----
X = np.array([[1,1],[5,5],[1,2],[4,5],[1,3],[6,5]])
y = np.array([-1,1,-1,1,-1,1])
w, b = np.zeros(2), 0
ev = []
for epoch in range(2):
    for i, (x, t) in enumerate(zip(X, y)):
        s = x @ w + b
        mis = bool(t * s <= 0)
        if mis:
            w = w + t * x; b = b + t
        if epoch == 0:
            ev.append(dict(i=i, t=int(t), s=int(s), mis=mis, w=[int(v) for v in w], b=int(b)))
term = f'{w} {b} {np.sign(X @ w + b)}'
assert term == '[ 2. -1.] -2 [-1.  1. -1.  1. -1.  1.]', term
assert [e['mis'] for e in ev] == [True, True, True, False, True, False]
assert [e['s'] for e in ev] == [0, -11, 12, 21, 8, 5]
assert w.tolist() == [2, -1] and b == -2

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('lab', 'Three sit on the left'), ('lab2', 'Three sit on the right'), ('split', 'Find a line that splits'),
        ('wb', 'The line is made of two weights'), ('score', 'The score of a point'), ('pos', 'A positive score says'), ('neg', 'A negative score says'),
        ('zero', 'We start with everything'), ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'),
        ('l4', 'Line four, w'), ('zeros', 'Np dot zeros makes'), ('l5', 'Line five, for epoch'), ('epoch', 'One epoch is one full'),
        ('l6', 'Line six, for x'), ('zip', 'Zip is plain Python'), ('l7', 'Line seven, if t'), ('atsign', 'The at sign is'),
        ('timest', 'Times t, a positive'), ('zeroless', 'Zero or less means'), ('l8', 'Line eight, w equals'), ('onmis', 'On a mistake, move'),
        ('l9', 'Line nine, b equals'), ('l10', 'Line ten prints'), ('run', 'Now run it'),
        ('pt1', 'First point'), ('s1', 'The score is zero'), ('u1', 'So w becomes'),
        ('pt2', 'Second point'), ('s2', 'The score is minus eleven'), ('u2', 'Add the point'),
        ('pt3', 'Third point'), ('s3', 'The score is twelve'), ('u3', 'Subtract the point'),
        ('pt4', 'Fourth point'), ('s4', 'The score is twenty one'), ('u4', 'which is right'),
        ('pt5', 'Fifth point'), ('s5', 'The score is eight'), ('u5', 'Subtract: w becomes'),
        ('pt6', 'Sixth point'), ('s6', 'The score is five'), ('four', 'That is four mistakes'), ('p2', 'no mistakes at all'),
        ('fin', 'The final print'), ('every', 'Every point is on'), ('recap', 'So the recap'),
        ('r1', 'compute the score'), ('r2', 'compare its sign'), ('r3', 'nudge w and b'), ('teaser', 'In part thirteen')]:
    A[key] = W.at(phrase)
# the sixth point has no update, the fourth neither; verdict = right at the end of the score sentence
for k, i in enumerate(range(6)):
    e = ev[i]; n = k + 1
    e['tc'] = A[f'pt{n}']; e['ts'] = A[f's{n}']
    e['tu'] = A[f'u{n}'] if e['mis'] else None
    e['tv'] = A[f'u{n}'] if i != 5 else A['four'] - 0.3
    if i == 5: e['tv'] = A['s6'] + 0.6
ev[3]['tv'] = A['u4']
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1,1],[5,5],[1,2],[4,5],[1,3],[6,5]])", ""],
        ["y = np.array([-1,1,-1,1,-1,1])", ""],
        ["w, b = np.zeros(2), 0", ""],
        ["for epoch in range(2):", ""],
        ["    for x, t in zip(X, y):", ""],
        ["        if t * (x @ w + b) <= 0:", ""],
        ["            w = w + t * x", ""],
        ["            b = b + t", ""],
        ["print(w, b, np.sign(X @ w + b))", ""]]
assert [l[0] for l in code] == open('../../code/part-12-perceptron.py').read().rstrip('\n').split('\n')

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'can one line split the points?', c='need')
S.add(A['lab'], '', '', 'left: answer -1', c='x')
S.add(A['lab2'], '', '', 'right: answer +1', c='need')
S.add(A['split'], '', '', 'find a line that splits them', c='ok')
S.add(A['wb'], '', '', 'line = weights w + bias b', c='seen')
S.add(A['score'], '', '', 'score = x . w + b', c='seen')
S.add(A['pos'], '', '', 'positive score: +1', c='need')
S.add(A['neg'], '', '', 'negative score: -1', c='x')
S.add(A['zero'], '', '', 'start at zero, fix mistakes', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: six points', c='x', hl=[2])
S.add(A['l3'], '', '', 'y: the right answers', c='need', hl=[3])
S.add(A['l4'], '', '', 'w, b: start at zero', c='seen', hl=[4])
S.add(A['zeros'], '', '', 'np.zeros(2): two zero weights', c='x', hl=[4])
S.add(A['l5'], '', '', 'two passes over the data', c='ok', hl=[5])
S.add(A['epoch'], '', '', 'epoch = one full pass', c='ok', hl=[5])
S.add(A['l6'], '', '', 'one point x at a time, answer t', c='x', hl=[6])
S.add(A['zip'], '', '', 'zip pairs each row with its label', c='need', hl=[6])
S.add(A['l7'], '', '', 'is the score on the wrong side?', c='seen', hl=[7])
S.add(A['atsign'], '', '', '@ is the dot product: the score', c='x', hl=[7])
S.add(A['timest'], '', '', 't * score > 0: right side', c='ok', hl=[7])
S.add(A['zeroless'], '', '', '<= 0: a mistake', c='need', hl=[7])
S.add(A['l8'], '', '', 'nudge w toward the right answer', c='need', hl=[8])
S.add(A['onmis'], '', '', '+1 point: pull in, -1 point: push away', c='seen', hl=[8])
S.add(A['l9'], '', '', 'same nudge for b', c='ok', hl=[9])
S.add(A['l10'], '', '', 'print w, b and the six signs', c='ok', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[6])
S.add(A['pt1'], '', '', 'point (1, 1), answer -1', c='x', hl=[6])
S.add(A['s1'], '', '', 'score 0 counts as a mistake', c='need', hl=[7])
S.add(A['u1'], '', '', 'w = (-1, -1), b = -1', c='seen', hl=[8, 9])
S.add(A['pt2'], '', '', 'point (5, 5), answer +1', c='need', hl=[6])
S.add(A['s2'], '', '', 'score -11: wrong', c='x', hl=[7])
S.add(A['u2'], '', '', 'w = (4, 4), b = 0', c='seen', hl=[8, 9])
S.add(A['pt3'], '', '', 'point (1, 2), answer -1', c='x', hl=[6])
S.add(A['s3'], '', '', 'score 12, should be negative', c='need', hl=[7])
S.add(A['u3'], '', '', 'w = (3, 2), b = -1', c='seen', hl=[8, 9])
S.add(A['pt4'], '', '', 'point (4, 5), answer +1', c='need', hl=[6])
S.add(A['s4'], '', '', 'score 21: right', c='ok', hl=[7])
S.add(A['u4'], '', '', 'nothing changes', c='ok', hl=[7])
S.add(A['pt5'], '', '', 'point (1, 3), answer -1', c='x', hl=[6])
S.add(A['s5'], '', '', 'score 8: wrong', c='need', hl=[7])
S.add(A['u5'], '', '', 'w = (2, -1), b = -2', c='seen', hl=[8, 9])
S.add(A['pt6'], '', '', 'point (6, 5), answer +1', c='need', hl=[6])
S.add(A['s6'], '', '', 'score 5: right', c='ok', hl=[7])
S.add(A['four'], '', '', '4 mistakes in the first pass', c='need', hl=[5])
S.add(A['p2'], '', '', 'second pass: no mistakes', c='ok', hl=[5])
S.add(A['fin'], '', '', 'w = (2, -1), b = -2', c='ok', hl=[10])
S.add(A['every'], '', '', 'all six signs match y', c='ok', hl=[10])
S.add(A['recap'], '', '', 'score, compare, nudge', c='need', hl=[7, 8, 9])
S.add(A['r1'], '', '', 'compute the score', c='seen', hl=[7])
S.add(A['r2'], '', '', 'compare its sign with the answer', c='ok', hl=[7])
S.add(A['r3'], '', '', 'nudge w and b after a mistake', c='need', hl=[8, 9])
S.add(A['teaser'], '', '', 'part 13: activation functions', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='perceptron',
            series='ML, LINE BY LINE', part='PART 12', file='perceptron.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'zeros', 'zip', 'sign', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=11, codeLh=27, codeTop=52,
            titles=[dict(t=0, text='The Perceptron', sub='10 lines of NumPy, one neuron that learns'),
                    dict(t=A['recap'], text='The Perceptron', sub='score, compare, nudge', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), y=y.tolist(), ev=ev, term=[term], scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k_, v in A.items(): print(f'  {k_:9s}', f'{v:.2f}')
