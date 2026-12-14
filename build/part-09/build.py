"""Build spec.json for ML, Line by Line - part 09 (k-means clustering).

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
X = np.array([[1, 1], [1.6, 2], [2.2, 1.2], [1.2, 2.6], [4.4, 4.4], [5, 3.8], [3.9, 5], [5.2, 5.2]])
k = 2
c = np.array([[0.8, 4.6], [5.2, 0.8]])
c0 = c.copy(); hist = []
for step in range(4):
    diff = X[:, None] - c
    d = np.sqrt((diff ** 2).sum(axis=2))
    a = d.argmin(axis=1)
    c = np.array([X[a == j].mean(axis=0) for j in range(k)])
    hist.append((d, a, c))
term = f'{a} {c.round(2)}'
assert term == '[0 0 0 0 1 1 1 1] [[1.5  1.7 ]\n [4.62 4.6 ]]', term
a1, a2 = hist[0][1].tolist(), hist[1][1].tolist()
assert a1 == [0, 0, 1, 0, 0, 1, 0, 1] and a2 == [0, 0, 0, 0, 1, 1, 1, 1]
d0 = hist[0][0][0].round(2).tolist(); assert d0 == [3.61, 4.2]
c1, c2 = hist[0][2], hist[1][2]
assert c1.round(2).tolist() == [[2.42, 3.0], [4.13, 3.4]] and c2.round(2).tolist() == [[1.5, 1.7], [4.62, 4.6]]

# decision-tree teaser: same 8 points, cut at x = 3 splits them cleanly
cut = 3
assert all((X[:, 0] < cut) == (np.array(a2) == 0))

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, k'),
        ('l4', 'Line four, c'), ('l5', 'Line five, for step'), ('l6', 'Line six, diff'), ('none', 'That Nohn adds'),
        ('l7', 'Line seven squares'), ('tab', 'That gives a table'), ('l8', 'Line eight, a'), ('amin', 'Arg min picks'),
        ('l9', 'Line nine moves'), ('xat', 'X at a equals j picks'), ('mean', 'and dot mean'), ('lc', 'A list comprehension'),
        ('l10', 'Line ten prints'), ('run', 'Now run step one'), ('first', 'The first point'), ('asg', 'The assignments are'),
        ('c0', 'Center zero has five'), ('c1', 'Center one has three'), ('both', 'Both centers jump'),
        ('s2', 'Step two gives'), ('s2c', 'The centers land'), ('s34', 'Steps three and four'),
        ('fin', 'The final print'), ('recap', 'So the recap'), ('rs', 'measure the distance'),
        ('rq', 'take the arg min'), ('rn', 'move each center'), ('teaser', 'In part ten')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1,1],[1.6,2],[2.2,1.2],[1.2,2.6],[4.4,4.4],[5,3.8],[3.9,5],[5.2,5.2]])", ""],
        ["k = 2", ""],
        ["c = np.array([[0.8, 4.6], [5.2, 0.8]])", ""],
        ["for step in range(4):", ""],
        ["    diff = X[:, None] - c", ""],
        ["    d = np.sqrt((diff ** 2).sum(axis=2))", ""],
        ["    a = d.argmin(axis=1)", ""],
        ["    c = np.array([X[a == j].mean(axis=0) for j in range(k)])", ""],
        ["print(a, c.round(2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '', )
S.add(A['task'], '', '', 'no labels: find the groups', c='need')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: 8 points, 2 numbers each', c='x', hl=[2])
S.add(A['l3'], '', '', 'k = 2 groups', c='seen', hl=[3])
S.add(A['l4'], '', '', 'c: 2 starting centers (bad guess)', c='need', hl=[4])
S.add(A['l5'], '', '', 'repeat the two moves 4 times', c='seen', hl=[5])
S.add(A['l6'], '', '', 'every point minus every center', c='x', hl=[6])
S.add(A['none'], '', '', 'None: a new axis, 8 x 2 pairs', c='need', hl=[6])
S.add(A['l7'], '', '', 'square, sum axis=2, np.sqrt', c='ok', hl=[7])
S.add(A['tab'], '', '', 'd: 8 rows, 2 columns', c='seen', hl=[7])
S.add(A['l8'], '', '', '.argmin(axis=1): closest center', c='ok', hl=[8])
S.add(A['amin'], '', '', 'position of the smaller number', c='need', hl=[8])
S.add(A['l9'], '', '', 'move each center', c='ok', hl=[9])
S.add(A['xat'], '', '', 'X[a == j]: points that chose j', c='x', hl=[9])
S.add(A['mean'], '', '', '.mean(axis=0): their middle', c='need', hl=[9])
S.add(A['lc'], '', '', 'one new center per group', c='seen', hl=[9])
S.add(A['l10'], '', '', 'print groups and centers', c='x', hl=[10])
S.add(A['run'], '', '', 'run step one', hl=[5])
S.add(A['first'], '', '', 'point 0: 3.61 vs 4.2 -> center 0', c='x', hl=[7])
S.add(A['asg'], '', '', 'a = 0 0 1 0 0 1 0 1', c='need', hl=[8])
S.add(A['c0'], '', '', 'center 0: 5 points, mean (2.42, 3)', c='x', hl=[9])
S.add(A['c1'], '', '', 'center 1: 3 points, mean (4.13, 3.4)', c='need', hl=[9])
S.add(A['both'], '', '', 'both centers jump', c='ok', hl=[9])
S.add(A['s2'], '', '', 'step 2: a clean split', c='ok', hl=[8])
S.add(A['s2c'], '', '', 'centers land (1.5, 1.7) (4.62, 4.6)', c='ok', hl=[9])
S.add(A['s34'], '', '', 'steps 3 and 4: nothing changes', c='seen', hl=[5])
S.add(A['fin'], '', '', 'groups: 0 0 0 0 1 1 1 1', c='ok', hl=[10])
S.add(A['recap'], '', '', 'measure, argmin, mean', c='need', hl=[7, 8, 9])
S.add(A['rs'], '', '', 'measure: np.sqrt of the sums', c='seen', hl=[7])
S.add(A['rq'], '', '', 'assign: .argmin(axis=1)', c='ok', hl=[8])
S.add(A['rn'], '', '', 'move: .mean(axis=0), repeat', c='need', hl=[9])
S.add(A['teaser'], '', '', 'part 10: decision tree', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='kmeans',
            series='ML, LINE BY LINE', part='PART 09', file='kmeans.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'sqrt', 'sum', 'argmin', 'mean', 'range', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=11, codeLh=30, codeTop=52,
            titles=[dict(t=0, text='k-Means Clustering', sub='10 lines of NumPy, no labels at all'),
                    dict(t=A['recap'], text='k-Means Clustering', sub='measure, argmin, mean', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), a1=a1, a2=a2, c0=[[0.8, 4.6], [5.2, 0.8]], c1=c1.tolist(), c2=c2.tolist(), d0=d0,
                    term=term.split('\n'), scenes=scenes, at=A, tree=dict(pts=X.tolist(), cut=cut)))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k_, v in A.items(): print(f'  {k_:9s}', f'{v:.2f}')
