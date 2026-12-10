"""Build spec.json for ML, Line by Line - part 05 (L2 regularization / ridge).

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
F = np.vander(x / 7, 6)
xs = np.linspace(0, 7, 100)
runs, lines = [], []
for lam in (0, 0.1, 1, 10):
    M = F[tr].T @ F[tr] + lam * np.eye(6)
    w = np.linalg.solve(M, F[tr].T @ y[tr]); p = F @ w
    seen = np.mean((p[tr] - y[tr]) ** 2); new = np.mean((p[te] - y[te]) ** 2)
    line = f"{lam} {np.abs(w).max().round(1)} {seen.round(2)} {new.round(2)}"
    lines.append(line)
    runs.append(dict(lam=lam, wmax=float(np.abs(w).max().round(1)), seen=float(seen), new=float(new), p=p.tolist(),
                     curve=[[float(a), float(b)] for a, b in zip(xs, np.vander(xs / 7, 6) @ w)]))
assert lines == ['0 983.7 0.0 20.53', '0.1 7.8 1.53 2.68', '1 4.0 4.26 1.18', '10 2.2 25.1 12.35'], lines

rng = np.random.default_rng(5)
pts = [[float(a), float(b), 0] for a, b in rng.normal([-3, -1.4], .8, (7, 2))] + [[float(a), float(b), 1] for a, b in rng.normal([3, 1.4], .8, (7, 2))]
order = rng.permutation(len(pts)); pts = [pts[i] for i in order]

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('same', 'Last time, a curve'), ('punish', 'we punish it'), ('four', 'The first four lines'),
        ('l5', 'Line five is new'), ('vander', 'Vander builds a grid'), ('cols', 'the six columns'), ('divide', 'Dividing x by seven'),
        ('mult', 'Now a straight multiply'), ('loop', 'The loop tries four'), ('price', 'Lambda is the price'),
        ('inside', 'Inside it, M equals'), ('atsign', 'The at sign multiplies'), ('flips', 'flips the grid'),
        ('eyeW', 'And np dot eye of six'), ('adding', 'Adding lambda times it'), ('solveL', 'Then w equals'),
        ('solvef', 'Solve finds'), ('pL', 'Then p equals'), ('losses', 'Seen and new are'), ('prnt', 'And print shows'),
        ('run', 'Now run it'), ('r0', 'With lambda zero'), ('w0', 'The biggest weight is nine'), ('s0', 'The training error is zero'),
        ('n0', 'and the test error is twenty'), ('r1', 'Lambda zero point one'), ('w1', 'The biggest weight drops'),
        ('s1', 'The training error rises'), ('n1', 'But the test error falls'), ('r2', 'Lambda one. The biggest'),
        ('w2', 'The biggest weight is four'), ('s2', 'The training error is higher'), ('n2', 'But the test error is the lowest'),
        ('nearly', 'It is nearly a line'), ('r3', 'Lambda ten'), ('w3', 'The weights are tiny'),
        ('s3', 'The training error is twenty five'), ('n3', 'and the test error is twelve'), ('best', 'So the best lambda'),
        ('recap', 'So the recap'), ('rh', 'add lambda times'), ('rf', 'so big weights'), ('rc', 'and pick the lambda'),
        ('teaser', 'In part six')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["x = np.arange(8)", ""],
        ["y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])", ""],
        ["tr, te = [0, 1, 3, 4, 6, 7], [2, 5]", ""],
        ["F = np.vander(x / 7, 6)", ""],
        ["for lam in (0, 0.1, 1, 10):", ""],
        ["    M = F[tr].T @ F[tr] + lam * np.eye(6)", ""],
        ["    w = np.linalg.solve(M, F[tr].T @ y[tr])", ""],
        ["    p = F @ w", ""],
        ["    seen = np.mean((p[tr] - y[tr]) ** 2)", ""],
        ["    new = np.mean((p[te] - y[te]) ** 2)", ""],
        ["    print(lam, np.abs(w).max().round(1), seen.round(2), new.round(2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'same 8 points, same train / test split', c='need')
S.add(A['same'], '', '', 'last time: test error 20.53', c='bad')
S.add(A['punish'], '', '', 'keep the curve, punish huge weights', c='need')
S.add(A['four'], '', '', 'old friends: x, y, tr, te', hl=[1, 2, 3, 4])
S.add(A['l5'], '', '', 'F: a grid of powers of x', c='need', hl=[5])
S.add(A['vander'], '', '', 'np.vander: one row per point', hl=[5])
S.add(A['cols'], '', '', '6 columns: x^5 ... x^0 (= 1)', c='x', hl=[5])
S.add(A['divide'], '', '', 'x / 7 keeps columns in 0..1', hl=[5])
S.add(A['mult'], '', '', 'F times 6 weights = the curve', c='ok', hl=[5])
S.add(A['loop'], '', '', 'try 4 values of lambda', hl=[6])
S.add(A['price'], '', '', 'lambda = price of a big weight', c='need', hl=[6])
S.add(A['inside'], '', '', 'M = F.T @ F + lambda * identity', hl=[7])
S.add(A['atsign'], '', '', '@ multiplies matrices', c='x', hl=[7])
S.add(A['flips'], '', '', '.T flips the grid', c='x', hl=[7])
S.add(A['eyeW'], '', '', 'np.eye(6): ones on the diagonal', c='need', hl=[7])
S.add(A['adding'], '', '', 'lambda * eye = a price on every weight', c='need', hl=[7])
S.add(A['solveL'], '', '', 'np.linalg.solve: the 6 weights', hl=[8])
S.add(A['solvef'], '', '', 'best fit, price included', c='ok', hl=[8])
S.add(A['pL'], '', '', 'p = F @ w: curve at all 8 points', hl=[9])
S.add(A['losses'], '', '', 'seen / new: same two losses', c='need', hl=[10, 11])
S.add(A['prnt'], '', '', 'print lambda, max |w|, seen, new', hl=[12])
S.add(A['run'], '', '', 'run it', hl=[6])
S.add(A['r0'], '', '', 'lambda 0: no price', c='bad', hl=[6])
S.add(A['w0'], '', '', 'biggest weight 983.7', c='bad', hl=[12])
S.add(A['s0'], '', '', 'seen error 0', c='x', hl=[10])
S.add(A['n0'], '', '', 'new error 20.53', c='bad', hl=[11])
S.add(A['r1'], '', '', 'lambda 0.1', c='need', hl=[6])
S.add(A['w1'], '', '', 'biggest weight 7.8', c='need', hl=[12])
S.add(A['s1'], '', '', 'seen error 1.53', c='x', hl=[10])
S.add(A['n1'], '', '', 'new error 2.68', c='ok', hl=[11])
S.add(A['r2'], '', '', 'lambda 1', c='ok', hl=[6])
S.add(A['w2'], '', '', 'biggest weight 4.0', c='need', hl=[12])
S.add(A['s2'], '', '', 'seen error 4.26', c='x', hl=[10])
S.add(A['n2'], '', '', 'new error 1.18: the lowest', c='ok', hl=[11])
S.add(A['nearly'], '', '', 'x=2: 4.5, x=5: 9. nearly a line', c='ok', hl=[9])
S.add(A['r3'], '', '', 'lambda 10: price too high', c='seen', hl=[6])
S.add(A['w3'], '', '', 'weights tiny, no bend', c='seen', hl=[12])
S.add(A['s3'], '', '', 'seen error 25.1', c='x', hl=[10])
S.add(A['n3'], '', '', 'new error 12.35', c='bad', hl=[11])
S.add(A['best'], '', '', 'best lambda = best TEST score', c='ok', hl=[6, 11])
S.add(A['recap'], '', '', 'add lambda * I, pick lowest new error', c='need', hl=[7, 11])
S.add(A['rh'], '', '', 'add lambda * identity', c='need', hl=[7])
S.add(A['rf'], '', '', 'big weights cost more', c='x', hl=[8])
S.add(A['rc'], '', '', 'pick the lowest new error', c='ok', hl=[11])
S.add(A['teaser'], '', '', 'part 6: yes or no', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='ridge',
            series='ML, LINE BY LINE', part='PART 05', file='regularization.py', lang='python', handle='p4prateek.tech',
            fns=['arange', 'array', 'vander', 'eye', 'linalg', 'solve', 'mean', 'np', 'abs', 'max', 'round'], code=code, cmCol=44, codeY=690, codeH=490, codeFs=14, codeLh=32, codeTop=52,
            titles=[dict(t=0, text='Regularization', sub='12 lines of NumPy, a price on big weights'),
                    dict(t=A['recap'], text='Regularization', sub='lambda times the identity', color='#ffb454')],
            steps=S.steps,
            sp=dict(x=x.tolist(), y=y.tolist(), tr=tr, te=te, runs=runs, lines=lines, F=F.tolist(), scenes=scenes, at=A,
                    tz=dict(pts=pts, ang=[0.2, 2.03])))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k, v in A.items(): print(f'  {k:7s} {v:.2f}')
