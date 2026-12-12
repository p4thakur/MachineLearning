"""Build spec.json for ML, Line by Line - part 07 (cross-entropy loss).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib, io, contextlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run ----
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
w, b = np.zeros(2), 0.0
trace, c0, c1 = [], None, None
for step in range(200):
    trace.append([float(w[0]), float(w[1]), float(b)])
    p = 1 / (1 + np.exp(-(X @ w + b)))
    per = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    loss = per.mean()
    if step == 0: first = loss; c0 = per.tolist()
    err = p - y
    w -= 0.5 * X.T @ err / 6
    b -= 0.5 * err.mean()
c1 = per.tolist()
trace.append([float(w[0]), float(w[1]), float(b)])
term = '%s %s %s' % (first.round(2), loss.round(2), -np.log([0.9, 0.5, 0.01]).round(2))
assert term == '0.69 0.08 [0.11 0.69 4.61]', term

q = np.linspace(0.008, 1, 160)
cl = lambda f: [[float(a), float(f(a))] for a in q]
ce = dict(yes=cl(lambda a: -np.log(a)), no=cl(lambda a: -np.log(1 - a + 1e-9)), q=cl(lambda a: -np.log(a)), sq=cl(lambda a: (1 - a) ** 2),
          marks=[[pp, float(-np.log(pp)), f'{-np.log(pp):.2f}', dx, dy, col] for pp, dx, dy, col in [(0.9, 14, -14, 'ok'), (0.5, 14, -14, 'need'), (0.01, 16, 4, 'bad')]])
sqmark = [0.01, 0.98, 'squared 0.98']
zs = np.linspace(-4, 4, 120); z0 = -1.5; p0 = 1 / (1 + np.exp(-z0)); sl = p0 - 1
f = lambda z: float(np.log1p(np.exp(-z)))
tan = dict(curve=[[float(z), f(z)] for z in zs], pt=[z0, f(z0)], tan=[[z0 - 1.6, f(z0) - sl * 1.6], [z0 + 1.6, f(z0) + sl * 1.6]])
# knn teaser: tiny dataset, k=3 nearest to the query
pts = [[1, 4, 0], [2, 5, 0], [1, 2, 0], [2, 3, 0], [5, 1, 1], [4, 2, 1], [5, 4, 1], [4, 5, 1], [3, 2, 1]]
qpt = [3.2, 3.4]
d = sorted(((np.hypot(a - qpt[0], b2 - qpt[1]), c) for a, b2, c in pts))
r = float(d[2][0]) + 0.05
votes = '%d yes, %d no' % (sum(c for _, c in d[:3]), 3 - sum(c for _, c in d[:3]))
knn = dict(pts=pts, q=qpt, r=r, votes=votes)

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('never', 'It can never charge'), ('gentle', 'That is far too gentle'),
        ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'), ('l4', 'Line four'),
        ('l5', 'Line five'), ('l6', 'Line six is the sigmoid'), ('l7', 'Line seven is the new'),
        ('half1', 'For a yes point'), ('half2', 'For a no point'), ('either', 'Either way'), ('dmean', 'And dot mean averages'),
        ('l8', 'Line eight saves'), ('l9', 'Line nine'), ('l10', 'Line ten'), ('l11', 'Line eleven'), ('l12', 'And line twelve'),
        ('run', 'Now run it'), ('step1', 'Step one'), ('avg', 'The average is'), ('guessing', 'That is the loss of a model'),
        ('jump', 'Now jump to step'), ('fall', 'The loss has fallen'), ('last', 'Look at the three costs'),
        ('c09', 'A yes point given'), ('c05', 'A chance of one half'), ('c001', 'And a chance of zero point zero one'),
        ('sq', 'Squared error charged'), ('ce5', 'Cross entropy charges'), ('shoots', 'The curve of minus'),
        ('slope', 'That is why the nudge'), ('exactly', 'is exactly p minus y'), ('alongw', 'So err equals'),
        ('recap', 'So the recap'), ('rs', 'score with'), ('rq', 'squeeze with'), ('rc', 'charge minus'), ('rn', 'and nudge'),
        ('teaser', 'In part eight'), ('circle', 'a circle growing')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])", ""],
        ["y = np.array([0, 0, 0, 1, 1, 1])", ""],
        ["w, b = np.zeros(2), 0.0", ""],
        ["for step in range(200):", ""],
        ["    p = 1 / (1 + np.exp(-(X @ w + b)))", ""],
        ["    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()", ""],
        ["    if step == 0: first = loss", ""],
        ["    err = p - y", ""],
        ["    w -= 0.5 * X.T @ err / 6", ""],
        ["    b -= 0.5 * err.mean()", ""],
        ["print(first.round(2), loss.round(2), -np.log([0.9, 0.5, 0.01]).round(2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'same 6 points, same model: now measure the loss', c='need')
S.add(A['never'], '', '', 'squared error never charges more than 1', c='bad')
S.add(A['gentle'], '', '', 'far too gentle for a confident mistake', c='bad')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: 6 points, 2 numbers each', c='x', hl=[2])
S.add(A['l3'], '', '', 'y: 0 = no, 1 = yes', c='need', hl=[3])
S.add(A['l4'], '', '', 'w: 2 weights, b: 1 bias, all zero', c='x', hl=[4])
S.add(A['l5'], '', '', '200 steps', c='seen', hl=[5])
S.add(A['l6'], '', '', 'sigmoid from part 6: score -> chance p', c='seen', hl=[6])
S.add(A['l7'], '', '', 'the new idea: cross entropy', c='need', hl=[7])
S.add(A['half1'], '', '', 'yes point (y = 1): -np.log(p)', c='need', hl=[7])
S.add(A['half2'], '', '', 'no point (y = 0): -np.log(1 - p)', c='x', hl=[7])
S.add(A['either'], '', '', '-log of the true answer\'s chance', c='ok', hl=[7])
S.add(A['dmean'], '', '', '.mean(): average over the 6 points', c='seen', hl=[7])
S.add(A['l8'], '', '', 'keep the very first loss', c='seen', hl=[8])
S.add(A['l9'], '', '', 'err = p - y', c='bad', hl=[9])
S.add(A['l10'], '', '', 'update the weights', c='x', hl=[10])
S.add(A['l11'], '', '', 'same for the bias', c='need', hl=[11])
S.add(A['l12'], '', '', 'print first loss, last loss, 3 costs', c='x', hl=[12])
S.add(A['run'], '', '', 'run it', hl=[5])
S.add(A['step1'], '', '', 'step 1: every chance is 0.5', c='seen', hl=[6])
S.add(A['avg'], '', '', 'every point costs -log(0.5) = 0.69', c='bad', hl=[7])
S.add(A['guessing'], '', '', 'the loss of a model that only guesses', c='need', hl=[7, 8])
S.add(A['jump'], '', '', 'jump to step 200', c='seen', hl=[5])
S.add(A['fall'], '', '', 'the loss fell to 0.08', c='ok', hl=[7, 12])
S.add(A['last'], '', '', 'the three costs on the last line', c='x', hl=[12])
S.add(A['c09'], '', '', 'chance 0.9 on the truth: cost 0.11', c='ok', hl=[12])
S.add(A['c05'], '', '', 'chance 0.5: cost 0.69', c='need', hl=[12])
S.add(A['c001'], '', '', 'chance 0.01, confident and wrong: 4.61', c='bad', hl=[12])
S.add(A['sq'], '', '', 'squared error charged only 0.98', c='bad', hl=[12])
S.add(A['ce5'], '', '', 'cross entropy: almost 5x more', c='ok', hl=[12])
S.add(A['shoots'], '', '', '-log(p) shoots up as the chance -> 0', c='bad', hl=[7])
S.add(A['slope'], '', '', 'why the nudge works', c='need', hl=[9])
S.add(A['exactly'], '', '', 'slope of the loss = p - y', c='ok', hl=[9])
S.add(A['alongw'], '', '', 'err was the gradient all along', c='ok', hl=[9, 10])
S.add(A['recap'], '', '', 'score, squeeze, charge, nudge', c='need', hl=[6, 7, 9])
S.add(A['rs'], '', '', 'score: X @ w + b', c='x', hl=[6])
S.add(A['rq'], '', '', 'squeeze: the sigmoid', c='seen', hl=[6])
S.add(A['rc'], '', '', 'charge: -log of the true chance', c='bad', hl=[7])
S.add(A['rn'], '', '', 'nudge: p - y', c='ok', hl=[9, 10])
S.add(A['teaser'], '', '', 'part 8: k nearest neighbors', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='xent',
            series='ML, LINE BY LINE', part='PART 07', file='cross_entropy.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'zeros', 'exp', 'log', 'mean', 'round', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=13, codeLh=30, codeTop=52,
            titles=[dict(t=0, text='Cross-entropy loss', sub='12 lines of NumPy, the cost of a wrong answer'),
                    dict(t=A['recap'], text='Cross-entropy loss', sub='score, squeeze, charge, nudge', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), y=y.tolist(), trace=trace, c0=c0, c1=c1, loss0=float(first), loss1=float(loss), term=term,
                    ce=ce, sqmark=sqmark, tan=tan, knn=knn, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k, v in A.items(): print(f'  {k:9s}', f'{v:.2f}')
