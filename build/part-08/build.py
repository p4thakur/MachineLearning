"""Build spec.json for ML, Line by Line - part 08 (k nearest neighbors).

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
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
q = np.array([3, 3])
k = 3
d = np.sqrt(((X - q) ** 2).sum(axis=1))
near = np.argsort(d)[:k]
votes = np.bincount(y[near])
label = votes.argmax()
term = f'{d.round(2)} {near} {votes} {label}'
assert term == '[2.24 2.24 1.   1.41 2.   2.83] [2 3 4] [1 2] 1', term
assert d[near].max() == 2.0 and (d <= 2.0).sum() == 3
d1 = float(d[np.argsort(d)[0]]); assert d1 == 1.0

# k-means teaser: real run on 8 unlabeled points
P = np.array([[1, 1], [1.6, 2], [2.2, 1.2], [1.2, 2.6], [4.4, 4.4], [5, 3.8], [3.9, 5], [5.2, 5.2]])
C = np.array([[0.8, 4.6], [5.2, 0.8]])
states = []
for it in range(6):
    a = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
    states.append(dict(c=C.tolist(), a=a.tolist()))
    newC = np.array([P[a == j].mean(0) if (a == j).any() else C[j] for j in range(2)])
    if np.allclose(newC, C): break
    C = newC
km = dict(pts=P.tolist(), states=states)
print('kmeans states:', len(states))

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'),
        ('l4', 'Line four, q'), ('l5', 'Line five, k'), ('l6', 'Line six measures'), ('xmq', 'X minus q subtracts'),
        ('sq', 'Double star two'), ('sm', 'Dot sum with axis'), ('rt', 'And np dot square root'),
        ('l7', 'Line seven, near'), ('notret', 'does not return the distances'), ('pos', 'It returns the positions'),
        ('keep', 'Keeping the first three'), ('l8', 'Line eight, votes'), ('yat', 'Y at near picks'),
        ('bc', 'np dot bin count counts'), ('l9', 'Line nine, label'), ('l10', 'And line ten prints'),
        ('run', 'Now run it'), ('dist', 'The distances are'), ('p2', 'The closest point is at'), ('p3', 'Next is position three'),
        ('p4', 'Then position four'), ('circle', 'A circle of radius two'), ('votes', 'The votes are one'),
        ('label', 'So the label is'), ('notice', 'Notice what did not'), ('nothing', 'Nothing was trained'),
        ('price', 'The price is'), ('kmat', 'And k matters'), ('recap', 'So the recap'), ('rs', 'measure the distance'),
        ('rq', 'sort to find'), ('rn', 'count their votes'), ('teaser', 'In part nine'), ('nolabels', 'no labels at all')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])", ""],
        ["y = np.array([0, 0, 0, 1, 1, 1])", ""],
        ["q = np.array([3, 3])", ""],
        ["k = 3", ""],
        ["d = np.sqrt(((X - q) ** 2).sum(axis=1))", ""],
        ["near = np.argsort(d)[:k]", ""],
        ["votes = np.bincount(y[near])", ""],
        ["label = votes.argmax()", ""],
        ["print(d.round(2), near, votes, label)", ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'a new point: yes or no?', c='need')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: 6 points, 2 numbers each', c='x', hl=[2])
S.add(A['l3'], '', '', 'y: 0 = no, 1 = yes', c='need', hl=[3])
S.add(A['l4'], '', '', 'q: the new point', c='seen', hl=[4])
S.add(A['l5'], '', '', 'k = 3 neighbors vote', c='seen', hl=[5])
S.add(A['l6'], '', '', 'distance to every point', c='seen', hl=[6])
S.add(A['xmq'], '', '', 'X - q: all 6 rows at once', c='x', hl=[6])
S.add(A['sq'], '', '', '** 2: square each number', c='x', hl=[6])
S.add(A['sm'], '', '', '.sum(axis=1): add each row', c='need', hl=[6])
S.add(A['rt'], '', '', 'np.sqrt: 6 distances', c='ok', hl=[6])
S.add(A['l7'], '', '', 'np.argsort: positions, closest first', c='ok', hl=[7])
S.add(A['pos'], '', '', 'positions, not distances', c='seen', hl=[7])
S.add(A['keep'], '', '', '[:k] keeps the 3 closest', c='ok', hl=[7])
S.add(A['l8'], '', '', 'np.bincount: count the labels', c='need', hl=[8])
S.add(A['yat'], '', '', 'y[near]: labels of the 3 neighbors', c='x', hl=[8])
S.add(A['bc'], '', '', 'how many 0s, how many 1s', c='need', hl=[8])
S.add(A['l9'], '', '', '.argmax(): the biggest count', c='ok', hl=[9])
S.add(A['l10'], '', '', 'print all four', c='x', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[6])
S.add(A['dist'], '', '', 'six distances', c='seen', hl=[6])
S.add(A['p2'], '', '', 'closest: position 2, distance 1 (no)', c='x', hl=[7])
S.add(A['p3'], '', '', 'next: position 3, 1.41 (yes)', c='need', hl=[7])
S.add(A['p4'], '', '', 'then: position 4, 2.0 (yes)', c='need', hl=[7])
S.add(A['circle'], '', '', 'radius 2 catches exactly 3', c='ok', hl=[7])
S.add(A['votes'], '', '', 'votes: 1 no, 2 yes', c='need', hl=[8])
S.add(A['label'], '', '', 'label = 1: yes', c='ok', hl=[9])
S.add(A['notice'], '', '', 'what did not happen', c='bad')
S.add(A['nothing'], '', '', 'nothing was trained', c='bad')
S.add(A['price'], '', '', 'cost: all n points, O(n)', c='bad', hl=[6])
S.add(A['kmat'], '', '', 'k = 1: only the closest votes -> no', c='x', hl=[5])
S.add(A['recap'], '', '', 'measure, sort, vote', c='need', hl=[6, 7, 8])
S.add(A['rs'], '', '', 'measure: np.sqrt of the sums', c='seen', hl=[6])
S.add(A['rq'], '', '', 'sort: np.argsort', c='ok', hl=[7])
S.add(A['rn'], '', '', 'vote: bincount + argmax', c='need', hl=[8, 9])
S.add(A['teaser'], '', '', 'part 9: k-means clustering', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='knn',
            series='ML, LINE BY LINE', part='PART 08', file='knn.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'sqrt', 'sum', 'argsort', 'bincount', 'argmax', 'round', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=13, codeLh=30, codeTop=52,
            titles=[dict(t=0, text='k-Nearest Neighbors', sub='10 lines of NumPy, no training at all'),
                    dict(t=A['recap'], text='k-Nearest Neighbors', sub='measure, sort, vote', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), y=y.tolist(), q=q.tolist(), d=d.tolist(), near=near.tolist(), R=2.0, d1=d1, term=term,
                    nearS='[2 3 4]', votesS='[1 2]', km=km, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k_, v in A.items(): print(f'  {k_:9s}', f'{v:.2f}')
