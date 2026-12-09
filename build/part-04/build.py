"""Build spec.json for ML, Line by Line - part 04 (train/test split, overfitting).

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
x = np.arange(8); y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])
tr, te = [0, 1, 3, 4, 6, 7], [2, 5]
xs = np.linspace(0, 7, 100)
fits, lines = {}, []
for deg in (1, 5):
    c = np.polyfit(x[tr], y[tr], deg); p = np.polyval(c, x)
    seen = float(np.mean((p[tr] - y[tr]) ** 2)); new = float(np.mean((p[te] - y[te]) ** 2))
    fits[deg] = dict(curve=[[float(a), float(b)] for a, b in zip(xs, np.polyval(c, xs))], p=p.tolist(), seen=seen, new=new)
    lines.append(f"{deg} {np.round(seen, 2)} {np.round(new, 2)}")
assert lines == ['1 1.41 3.77', '5 0.0 20.53'], lines
assert round(fits[1]['new'], 2) == 3.77 and round(fits[5]['new'], 2) == 20.53 and fits[5]['seen'] < 1e-9
assert round(fits[5]['p'][2], 1) == 1.9 and round(fits[5]['p'][5], 1) == 13.9

# teaser: ridge (L2) fits of the degree-5 curve on the 6 training points, lambda from 0 up
t = lambda v: np.vander(np.asarray(v) / 7.0, 6, increasing=True)
lams = [0.0] + list(np.geomspace(1e-5, 3e-1, 24))
curves = []
for lam in lams:
    R = lam * np.eye(6); R[0, 0] = 0
    w = np.linalg.solve(t(x[tr]).T @ t(x[tr]) + R + 1e-12 * np.eye(6), t(x[tr]).T @ y[tr])
    curves.append([[float(a), float(b)] for a, b in zip(xs[::3], t(xs[::3]) @ w)])
allv = [b for cv in curves for _, b in cv]
assert -3 < min(allv) and max(allv) < 20, (min(allv), max(allv))

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('hold', 'So we hold two points back'), ('testpts', 'The points at x equals two'),
        ('train', 'The other six'), ('question', 'The question is not'),
        ('imp', 'The first line imports'), ('xarr', 'np dot a range'), ('yarr', 'And np dot array writes y'),
        ('trte', 'Next, t r and t e'), ('trL', 'T r holds'), ('teL', 'T e holds'),
        ('loop', 'The for loop tries'), ('deg1w', 'Degree one is a straight'), ('deg5w', 'Degree five is a curve with'),
        ('inside', 'Inside it, c equals'), ('onlytr', 'It takes only the training'), ('pval', 'Then np dot poly val'),
        ('two', 'Now two losses'), ('seenL', 'Seen is the mean'), ('newL', 'New is the same'), ('prnt', 'And print shows'),
        ('run', 'Now run it'), ('d1', 'Degree one is a line'), ('trainE', 'On the training points'), ('testE', 'On the two test points'),
        ('little', 'A little worse'), ('d5', 'Now degree five'), ('six', 'Six training points'), ('pass', 'So it can pass'),
        ('zero', 'The training error is zero'), ('perfect', 'A perfect score'), ('look', 'But look at the test'),
        ('x2', 'At x equals two, the true'), ('x5', 'At x equals five, the truth'), ('terr', 'The test error is twenty'),
        ('five', 'That is more than five'), ('zeroT', 'Zero on the training data'), ('over', 'That is overfitting'),
        ('mem', 'The curve did not learn'), ('recap', 'So the recap'), ('rh', 'hold some points back'), ('rf', 'fit on the rest'),
        ('rc', 'compare the seen'), ('rm', 'When the seen error is tiny'), ('teaser', 'In part five')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["x = np.arange(8)", ""],
        ["y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])", ""],
        ["tr, te = [0, 1, 3, 4, 6, 7], [2, 5]", ""],
        ["for deg in (1, 5):", ""],
        ["    c = np.polyfit(x[tr], y[tr], deg)", ""],
        ["    p = np.polyval(c, x)", ""],
        ["    seen = np.mean((p[tr] - y[tr]) ** 2)", ""],
        ["    new = np.mean((p[te] - y[te]) ** 2)", ""],
        ["    print(deg, seen.round(2), new.round(2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', '8 noisy points, roughly a line', c='need')
S.add(A['hold'], '', '', 'hold 2 points back as the test set', c='bad')
S.add(A['testpts'], '', '', 'test: x = 2 and x = 5', c='bad')
S.add(A['train'], '', '', 'train: the other 6', c='x')
S.add(A['question'], '', '', 'how does it do on points it has NOT seen?', c='need')
S.add(A['imp'], '', '', 'NumPy: math on whole arrays', hl=[1])
S.add(A['xarr'], '', '', 'x = 0 ... 7', hl=[2])
S.add(A['yarr'], '', '', 'y = the 8 noisy answers', hl=[3])
S.add(A['trte'], '', '', 'two lists of positions', hl=[4])
S.add(A['trL'], '', '', 'tr: the 6 training positions', c='x', hl=[4])
S.add(A['teL'], '', '', 'te: the 2 test positions', c='bad', hl=[4])
S.add(A['loop'], '', '', 'try degree 1, then degree 5', hl=[5])
S.add(A['deg1w'], '', '', 'degree 1 = straight line', c='ok', hl=[5])
S.add(A['deg5w'], '', '', 'degree 5 = five bends', c='need', hl=[5])
S.add(A['inside'], '', '', 'polyfit: best polynomial of that degree', hl=[6])
S.add(A['onlytr'], '', '', 'uses training points only', c='x', hl=[6])
S.add(A['pval'], '', '', 'polyval: the curve at all 8 positions', hl=[7])
S.add(A['two'], '', '', 'two losses, same formula', c='need', hl=[8, 9])
S.add(A['seenL'], '', '', 'seen: error on training rows', c='x', hl=[8])
S.add(A['newL'], '', '', 'new: error on test rows', c='bad', hl=[9])
S.add(A['prnt'], '', '', 'print degree, seen, new', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[5])
S.add(A['d1'], '', '', 'degree 1: 2.19 x + 0.57', c='ok', hl=[6])
S.add(A['trainE'], '', '', 'seen error = 1.41', c='x', hl=[8])
S.add(A['testE'], '', '', 'new error = 3.77', c='bad', hl=[9])
S.add(A['little'], '', '', 'a little worse on new points', c='ok', hl=[10])
S.add(A['d5'], '', '', 'degree 5: 6 numbers to tune', c='need', hl=[5, 6])
S.add(A['pass'], '', '', 'passes through every training point', c='need', hl=[6, 7])
S.add(A['zero'], '', '', 'seen error = 0', c='ok', hl=[8])
S.add(A['look'], '', '', 'but the test points...', c='bad', hl=[9])
S.add(A['x2'], '', '', 'x = 2: truth 6, curve 1.9', c='bad', hl=[9])
S.add(A['x5'], '', '', 'x = 5: truth 9, curve 13.9', c='bad', hl=[9])
S.add(A['terr'], '', '', 'new error = 20.53', c='bad', hl=[9, 10])
S.add(A['five'], '', '', 'more than 5x worse than the line', c='bad', hl=[10])
S.add(A['zeroT'], '', '', 'seen 0, new 20', c='bad', hl=[8, 9])
S.add(A['over'], '', '', 'overfitting', c='bad', hl=[10])
S.add(A['mem'], '', '', 'it memorized the noise', c='bad', hl=[10])
S.add(A['recap'], '', '', 'hold back, fit, compare', c='need', hl=[4, 6, 8, 9])
S.add(A['rh'], '', '', 'hold some points back', c='bad', hl=[4])
S.add(A['rf'], '', '', 'fit on the rest', c='need', hl=[6])
S.add(A['rc'], '', '', 'compare seen vs new', c='seen', hl=[8, 9])
S.add(A['rm'], '', '', 'tiny seen + big new = memorized', c='bad', hl=[10])
S.add(A['teaser'], '', '', 'part 5: calm the curve', c='need')
S.check()

at = dict(A)
spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='split',
            series='ML, LINE BY LINE', part='PART 04', file='overfitting.py', lang='python', handle='p4prateek.tech',
            fns=['arange', 'array', 'mean', 'np', 'polyfit', 'polyval', 'round'], code=code, cmCol=44, codeY=690, codeH=455, codeFs=17, codeLh=32, codeTop=52,
            titles=[dict(t=0, text='Overfitting', sub='10 lines of NumPy, a perfect score that lies'),
                    dict(t=A['recap'], text='Overfitting', sub='hold back, fit, compare', color='#ffb454')],
            steps=S.steps,
            sp=dict(x=x.tolist(), y=y.tolist(), tr=tr, te=te, fit1=fits[1], fit5=fits[5], lines=lines,
                    scenes=scenes, at=at, ridge=dict(lams=[float(l) for l in lams], curves=curves)))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k in ('task', 'hold', 'loop', 'run', 'd1', 'd5', 'terr', 'over', 'recap', 'teaser'):
    print(f'  {k:7s} {A[k]:.2f}')
