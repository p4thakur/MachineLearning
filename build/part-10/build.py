"""Build spec.json for ML, Line by Line - part 10 (decision tree, Gini split).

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
X = np.array([[1,1],[1.5,2.5],[2,1.5],[2.5,3.5],[3,4.5],[4,1.5],[4.5,3.5],[5,2.5]])
y = np.array([0,1,0,0,0,1,1,1])
def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()
best = (1, 0, 0); bars = []
for f in range(2):
    for t in np.unique(X[:, f]):
        m = X[:, f] <= t
        g = (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y)
        bars.append(dict(f=f, t=float(t), g=round(float(g), 4)))
        best = min(best, (g, f, t))
term = str(np.round(best, 2))
assert term == '[0.2 0.  3. ]', term
assert len(bars) == 13
def cut(t):
    m = X[:, 0] <= t
    g = (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y)
    return dict(t=t, nl=int(m.sum()), gl=round(float(gini(y[m])), 2), nr=int((~m).sum()), gr=round(float(gini(y[~m])), 2), g=round(float(g), 3) if t == 2.5 else round(float(g), 2))
cuts = {'3': cut(3), '4': cut(4), '2.5': cut(2.5)}
assert cuts['3'] == dict(t=3, nl=5, gl=0.32, nr=3, gr=0.0, g=0.2), cuts['3']
assert cuts['4']['g'] == 0.33 and cuts['2.5']['g'] == 0.375

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('stray', 'One of the ones'), ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'),
        ('l4', 'Line four defines'), ('l5', 'Line five, np dot bin'), ('l6', 'Line six, one minus'), ('pure', 'A pure group scores'),
        ('half', 'Our whole set'), ('l7', 'Line seven, best'), ('l8', 'Line eight, for f'), ('l9', 'Line nine, np dot unique'),
        ('l10', 'Line ten, m equals'), ('l11', 'Line eleven scores'), ('tilde', 'Tilde m flips'), ('wt', 'weighted by its size'),
        ('l12', 'Line twelve, min'), ('l13', 'Line thirteen prints'), ('run', 'Now run it'), ('cut3', 'Take the cut'),
        ('left', 'Five points fall left'), ('right', 'Three points fall right'), ('wtd', 'Weighted, that is'),
        ('cmp', 'Compare the cut at four'), ('c25', 'The cut at two point five'), ('thirteen', 'Out of thirteen'),
        ('fin', 'The final print'), ('recap', 'So the recap'), ('rs', 'score every cut'), ('rq', 'by its weighted'),
        ('rn', 'keep the smallest'), ('teaser', 'In part eleven')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1,1],[1.5,2.5],[2,1.5],[2.5,3.5],[3,4.5],[4,1.5],[4.5,3.5],[5,2.5]])", ""],
        ["y = np.array([0,1,0,0,0,1,1,1])", ""],
        ["def gini(y):", ""],
        ["    p = np.bincount(y) / len(y)", ""],
        ["    return 1 - (p ** 2).sum()", ""],
        ["best = (1, 0, 0)", ""],
        ["for f in range(2):", ""],
        ["    for t in np.unique(X[:, f]):", ""],
        ["        m = X[:, f] <= t", ""],
        ["        g = (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y)", ""],
        ["        best = min(best, (g, f, t))", ""],
        ["print(np.round(best, 2))", ""]]
assert [l[0] for l in code] == open('../../code/part-10-decision-tree.py').read().rstrip('\n').split('\n')

S = Steps(code)
S.add(0.01, '', '', '', )
S.add(A['task'], '', '', 'labels known: find the best cut', c='need')
S.add(A['stray'], '', '', 'one orange point strays left', c='x')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: 8 points, 2 features', c='x', hl=[2])
S.add(A['l3'], '', '', 'y: the labels, 0 or 1', c='need', hl=[3])
S.add(A['l4'], '', '', 'gini: how mixed is a group', c='seen', hl=[4])
S.add(A['l5'], '', '', 'np.bincount: count each class', c='x', hl=[5])
S.add(A['l6'], '', '', '1 - sum of squared shares', c='ok', hl=[6])
S.add(A['pure'], '', '', 'pure group = 0', c='ok', hl=[6])
S.add(A['half'], '', '', 'half and half = 0.5', c='need', hl=[6])
S.add(A['l7'], '', '', 'best: (score, feature, threshold)', c='seen', hl=[7])
S.add(A['l8'], '', '', 'loop over the 2 features', c='x', hl=[8])
S.add(A['l9'], '', '', 'np.unique: every value is a cut', c='ok', hl=[9])
S.add(A['l10'], '', '', 'mask: True = left of the cut', c='x', hl=[10])
S.add(A['l11'], '', '', 'score the cut', c='need', hl=[11])
S.add(A['tilde'], '', '', '~m flips True and False', c='seen', hl=[11])
S.add(A['wt'], '', '', 'weight each side by its size', c='ok', hl=[11])
S.add(A['l12'], '', '', 'min keeps the smaller tuple', c='ok', hl=[12])
S.add(A['l13'], '', '', 'print the best, rounded', c='x', hl=[13])
S.add(A['run'], '', '', 'run it', hl=[8])
S.add(A['cut3'], '', '', 'cut x <= 3', c='x', hl=[10])
S.add(A['left'], '', '', 'left: 5 points, gini 0.32', c='x', hl=[11])
S.add(A['right'], '', '', 'right: 3 points, gini 0', c='need', hl=[11])
S.add(A['wtd'], '', '', '5 x 0.32 / 8 = 0.2', c='ok', hl=[11])
S.add(A['cmp'], '', '', 'cut at 4: score 0.33', c='seen', hl=[11])
S.add(A['c25'], '', '', 'cut at 2.5: score 0.375', c='seen', hl=[11])
S.add(A['thirteen'], '', '', 'of 13 cuts, x <= 3 wins', c='ok', hl=[12])
S.add(A['fin'], '', '', 'best: (0.2, 0, 3)', c='ok', hl=[13])
S.add(A['recap'], '', '', 'gini, mask, min', c='need', hl=[6, 10, 12])
S.add(A['rs'], '', '', 'score: gini of both sides', c='seen', hl=[6])
S.add(A['rq'], '', '', 'weighted by size', c='x', hl=[11])
S.add(A['rn'], '', '', 'keep: min(best, ...)', c='need', hl=[12])
S.add(A['teaser'], '', '', 'part 11: naive Bayes', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='tree',
            series='ML, LINE BY LINE', part='PART 10', file='tree.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'bincount', 'sum', 'unique', 'min', 'round', 'range', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=11, codeLh=27, codeTop=52,
            titles=[dict(t=0, text='Decision Tree', sub='13 lines of NumPy, the best cut by Gini'),
                    dict(t=A['recap'], text='Decision Tree', sub='gini, mask, min', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), y=y.tolist(), cuts=cuts, bars=bars, best=dict(f=int(best[1]), t=float(best[2]), g=round(float(best[0]), 4)),
                    term=term.split('\n'), scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k_, v in A.items(): print(f'  {k_:9s}', f'{v:.2f}')
