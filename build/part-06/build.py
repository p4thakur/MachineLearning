"""Build spec.json for ML, Line by Line - part 06 (logistic regression + sigmoid).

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
trace, step1 = [], None
buf = io.StringIO()
for step in range(200):
    trace.append([float(w[0]), float(w[1]), float(b)])
    p = 1 / (1 + np.exp(-(X @ w + b)))
    err = p - y
    if step == 0:
        step1 = dict(p=p.tolist(), err=err.tolist(), g=(X.T @ err).tolist())
    w -= 0.5 * X.T @ err / 6
    b -= 0.5 * err.mean()
trace.append([float(w[0]), float(w[1]), float(b)])
with contextlib.redirect_stdout(buf):
    print(w.round(2), b.round(2), p.round(2))
term = buf.getvalue().strip()
assert term == '[ 2.05 -0.08] -5.78 [0.02 0.15 0.13 0.89 0.99 0.98]', term
assert step1['g'] == [-4.5, -3.0] and trace[1] == [0.375, 0.25, 0.0]
calc = ['column 1:  -4.5 / 6 = -0.75   so w1 = 0.375',
        'column 2:  -3.0 / 6 = -0.50   so w2 = 0.25',
        'bias: +0.5 x3 and -0.5 x3 cancel, b stays 0']
sigm = []
for z, t0, lab, dx, dy in [(4, 'bigpos', 'z = 4  ->  %.2f', -105, -16), (-4, 'bigneg', 'z = -4  ->  %.2f', 8, -26), (0, 'zero', 'z = 0  ->  0.5', 18, 28)]:
    pp = 1 / (1 + np.exp(-z)); sigm.append([z, float(pp), t0, lab % pp if '%' in lab else lab, dx, dy])
q = np.linspace(0.01, 1, 120)
tz = dict(curve=[[float(a), float(-np.log(a))] for a in q],
          marks=[[pp, float(-np.log(pp)), f'{pp} -> {-np.log(pp):.2f}', dx, dy, col]
                 for pp, dx, dy, col in [(0.9, 10, -16, 'ok'), (0.5, 12, -16, 'need'), (0.01, 14, 6, 'bad')]])

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('plain', 'A plain line fails'), ('need01', 'We need a number between'),
        ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'), ('answers', 'These are the answers'),
        ('l4', 'Line four'), ('twow', 'Two weights'), ('l5', 'Line five'), ('l6', 'Line six is the new'),
        ('xw', 'X at w gives'), ('plusb', 'and plus b shifts'), ('squeeze', 'squeeze that score'),
        ('bigpos', 'A big positive'), ('bigneg', 'A big negative'), ('zero', 'And a score of exactly'),
        ('l7', 'Line seven'), ('howfar', 'How far each chance'), ('l8', 'Line eight'), ('xtn', 'adds up the error'),
        ('avg', 'and dividing by six'), ('mineq', 'The minus equals moves'), ('l9', 'Line nine'), ('l10', 'And line ten'),
        ('run', 'Now run it'), ('step1', 'Step one'), ('errs', 'The error is plus'), ('col1', 'For the first column'),
        ('div', 'Divided by six'), ('w1', 'So the first weight rises'), ('col2', 'The second column gives'),
        ('cancel', 'The errors cancel'), ('jump', 'Now jump to step'), ('wts', 'The weights are two'),
        ('bias', 'The bias is minus'), ('second', 'The second weight is almost'), ('chances', 'And the six chances'),
        ('pt0', 'oh two'), ('pt1', 'one five'), ('pt2', 'one three'), ('pt3', 'eight nine'), ('pt4', 'nine nine'), ('pt5', 'nine eight'),
        ('lowhigh', 'Low for the no points'), ('halfline', 'The line where the chance'),
        ('recap', 'So the recap'), ('rs', 'score with'), ('rq', 'squeeze with'), ('rn', 'and nudge'),
        ('teaser', 'In part seven'), ('confident', 'where a confident wrong')]:
    A[key] = W.at(phrase)
A['pt'] = [A.pop(f'pt{i}') for i in range(6)]
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])", ""],
        ["y = np.array([0, 0, 0, 1, 1, 1])", ""],
        ["w, b = np.zeros(2), 0.0", ""],
        ["for step in range(200):", ""],
        ["    p = 1 / (1 + np.exp(-(X @ w + b)))", ""],
        ["    err = p - y", ""],
        ["    w -= 0.5 * X.T @ err / 6", ""],
        ["    b -= 0.5 * err.mean()", ""],
        ["print(w.round(2), b.round(2), p.round(2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '', )
S.add(A['task'], '', '', '6 points, 2 numbers each: no (0) or yes (1)', c='need')
S.add(A['plain'], '', '', 'a plain line gives any number', c='bad')
S.add(A['need01'], '', '', 'we need a chance between 0 and 1', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: 6 points, 2 numbers each', c='x', hl=[2])
S.add(A['l3'], '', '', 'y: the true answers, 0 = no, 1 = yes', c='need', hl=[3])
S.add(A['l4'], '', '', 'w: 2 weights, b: 1 bias, all zero', c='x', hl=[4])
S.add(A['l5'], '', '', '200 steps', c='seen', hl=[5])
S.add(A['l6'], '', '', 'the new idea: the sigmoid', c='need', hl=[6])
S.add(A['xw'], '', '', 'X @ w: a score for every point', c='x', hl=[6])
S.add(A['plusb'], '', '', '+ b shifts the score', c='x', hl=[6])
S.add(A['squeeze'], '', '', 'squeeze the score with 1 / (1 + e^-z)', c='seen', hl=[6])
S.add(A['bigpos'], '', '', 'big positive score -> near 1', c='ok', hl=[6])
S.add(A['bigneg'], '', '', 'big negative score -> near 0', c='ok', hl=[6])
S.add(A['zero'], '', '', 'score 0 -> exactly 0.5', c='ok', hl=[6])
S.add(A['l7'], '', '', 'err = p - y', c='bad', hl=[7])
S.add(A['howfar'], '', '', 'how far each chance is from the truth', c='bad', hl=[7])
S.add(A['l8'], '', '', 'update the weights', c='x', hl=[8])
S.add(A['xtn'], '', '', 'X.T @ err: error summed per column', c='x', hl=[8])
S.add(A['avg'], '', '', '/ 6: the average', c='x', hl=[8])
S.add(A['mineq'], '', '', '-= moves the weights against the error', c='ok', hl=[8])
S.add(A['l9'], '', '', 'same for the bias: err.mean()', c='need', hl=[9])
S.add(A['l10'], '', '', 'print weights, bias, six chances', c='x', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[5])
S.add(A['step1'], '', '', 'step 1: all weights 0, every chance 0.5', c='seen', hl=[6])
S.add(A['errs'], '', '', 'err: +0.5 for no points, -0.5 for yes', c='bad', hl=[7])
S.add(A['col1'], '', '', 'column 1: X.T @ err = -4.5', c='x', hl=[8])
S.add(A['div'], '', '', '-4.5 / 6 = -0.75', c='x', hl=[8])
S.add(A['w1'], '', '', 'w1 rises to 0.375', c='ok', hl=[8])
S.add(A['col2'], '', '', 'column 2: -3 / 6, w2 rises to 0.25', c='ok', hl=[8])
S.add(A['cancel'], '', '', 'errors cancel: b stays 0', c='need', hl=[9])
S.add(A['jump'], '', '', 'jump to step 200', c='seen', hl=[5])
S.add(A['wts'], '', '', 'w = 2.05, -0.08', c='ok', hl=[8, 10])
S.add(A['bias'], '', '', 'b = -5.78', c='need', hl=[9, 10])
S.add(A['second'], '', '', 'w2 is almost 0: column 1 decides', c='x', hl=[8])
S.add(A['chances'], '', '', 'the six chances', c='seen', hl=[10])
S.add(A['lowhigh'], '', '', 'low for no, high for yes', c='ok', hl=[10])
S.add(A['halfline'], '', '', 'p = 0.5 between the groups', c='ok', hl=[6])
S.add(A['recap'], '', '', 'score, squeeze, nudge', c='need', hl=[6, 7, 8])
S.add(A['rs'], '', '', 'score: X @ w + b', c='x', hl=[6])
S.add(A['rq'], '', '', 'squeeze: the sigmoid', c='seen', hl=[6])
S.add(A['rn'], '', '', 'nudge: p - y', c='ok', hl=[7, 8])
S.add(A['teaser'], '', '', 'part 7: why the nudge works', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='logistic',
            series='ML, LINE BY LINE', part='PART 06', file='logistic.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'zeros', 'exp', 'mean', 'round', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=14, codeLh=32, codeTop=52,
            titles=[dict(t=0, text='Logistic regression', sub='10 lines of NumPy, a line + a sigmoid'),
                    dict(t=A['recap'], text='Logistic regression', sub='score, squeeze, nudge', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), y=y.tolist(), trace=trace, pfinal=[float(v) for v in p.round(2)], tr_fin=trace[-1], step1=step1,
                    calc=calc, term=term, sigm=sigm, tz=tz, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k, v in A.items(): print(f'  {k:9s}', v if isinstance(v, list) else f'{v:.2f}')
