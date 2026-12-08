"""Build spec.json for ML, Line by Line - part 03 (many features, weight vector).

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
X = np.array([[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 2, 1]]); y = np.array([8, 2, 3, 3]); N = 100
w = np.zeros(3)
grad0 = (2 * X.T @ (X @ w - y) / len(y)).tolist()
trace = [[*map(float, w), float(np.mean((X @ w - y) ** 2))]]
for _ in range(N):
    err = X @ w - y
    w -= 0.1 * (2 * X.T @ err / len(y))
    trace.append([*map(float, w), float(np.mean((X @ w - y) ** 2))])
assert grad0 == [-8.5, -5.5, -10.5] and trace[0][3] == 21.5
assert [round(v, 2) for v in trace[1][:3]] == [0.85, 0.55, 1.05] and round(trace[1][3], 1) == 6.6
assert [round(v, 2) for v in trace[N][:3]] == [2, -1, 3]
printed = f"{w.round(2)} {np.mean((X @ w - y) ** 2).round(2)}"
assert printed == '[ 2. -1.  3.] 0.0', printed

# teaser: a degree-4 curve through 5 training points, then a new point
px_ = np.array([1., 2., 3., 4., 5.]); py_ = np.array([2.0, 3.6, 2.6, 5.4, 4.0])
co = np.polyfit(px_, py_, 4)
curve = [[float(x), float(np.polyval(co, x))] for x in np.linspace(1.0, 5.4, 120)]
newx = 5.3; newy = 0.8 * newx + 1.2
poly = dict(pts=[[float(a), float(b)] for a, b in zip(px_, py_)], curve=curve, newpt=[newx, newy], newcurve=float(np.polyval(co, newx)))
assert abs(np.polyval(co, newx) - newy) > 2 and max(abs(np.polyval(co, px_) - py_)) < 1e-6
assert -3 < min(c[1] for c in curve) and max(c[1] for c in curve) < 8, (min(c[1] for c in curve), max(c[1] for c in curve))

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('row0', 'The first row of X'), ('answers', 'The answers'), ('model', 'The model predicts'),
        ('wnot', 'So w is not'), ('imp', 'The first line imports'), ('arr', 'np dot array writes'), ('zeros', 'Next, np dot zeros'),
        ('loop', 'The for loop runs'), ('inside', 'Inside it'), ('mm', 'The at sign is matrix'), ('sub', 'Subtract y'),
        ('gradL', 'Now grad'), ('flip', 'X dot T flips'), ('xtat', 'X dot T at'), ('isgrad', 'That is the gradient'),
        ('avg', 'Two times that'), ('minus', 'Then w minus equals'), ('after', 'After the loop'), ('prnt', 'And print shows'),
        ('run', 'Now run it'), ('start', 'At the start'), ('errT', 'The errors are minus eight'), ('lossT', 'and the loss is'),
        ('gradT', 'The gradient is minus eight'), ('neg', 'All negative'), ('s1', 'After step one'),
        ('keep', 'Then the weights keep moving'), ('turn', 'turns around'), ('done', 'After one hundred steps'),
        ('check', 'Check the first row'), ('negT', 'The negative weight'), ('recap', 'So many features'),
        ('rp', 'Predict with'), ('rs', 'subtract the answers'), ('rf', 'flip with dot T'), ('rst', 'and step'),
        ('teaser', 'In part four')]:
    A[key] = W.at(phrase)
A['loop'] = A['loop']
run = [dict(t0=A['s1'], t1=A['s1'] + 1.2, s0=0, s1=1), dict(t0=A['keep'], t1=A['done'] + 1.0, s0=1, s1=N, log=True)]
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 2, 1]])", ""],
        ["y = np.array([8, 2, 3, 3])", ""],
        ["w = np.zeros(3)", ""],
        ["for step in range(100):", ""],
        ["    err = X @ w - y", ""],
        ["    grad = 2 * X.T @ err / len(y)", ""],
        ["    w -= 0.1 * grad", ""],
        ["loss = np.mean((X @ w - y) ** 2)", ""],
        ["print(w.round(2), loss.round(2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', '4 examples, 3 features each', c='need')
S.add(A['row0'], '', '', 'one example = one row of X', c='x')
S.add(A['answers'], '', '', 'y = the right answers', c='need')
S.add(A['model'], '', '', 'answer = weighted sum of features', c='need')
S.add(A['wnot'], '', '', 'w is a list of 3 numbers', c='need')
S.add(A['imp'], '', '', 'NumPy: math on whole arrays', hl=[1])
S.add(A['arr'], '', '', 'X: 4 rows × 3 columns', hl=[2, 3])
S.add(A['zeros'], '', '', 'three weights, all zero', hl=[4])
S.add(A['loop'], '', '', 'repeat 100 steps', hl=[5])
S.add(A['inside'], '', '', 'err = predictions − answers', hl=[6])
S.add(A['mm'], '', '', '@ = matrix multiply: 4 predictions at once', c='need', hl=[6])
S.add(A['sub'], '', '', 'subtract y: 4 errors', c='bad', hl=[6])
S.add(A['gradL'], '', '', 'gradient: one number per weight', c='seen', hl=[7])
S.add(A['flip'], '', '', 'X.T flips rows and columns', c='seen', hl=[7])
S.add(A['xtat'], '', '', 'each feature × errors, summed', c='seen', hl=[7])
S.add(A['avg'], '', '', '2 × ... / 4 = average', c='seen', hl=[7])
S.add(A['minus'], '', '', 'every weight steps against its gradient', c='ok', hl=[8])
S.add(A['after'], '', '', 'loss after training', hl=[9])
S.add(A['prnt'], '', '', 'print w and loss', hl=[10])
S.add(A['run'], '', '', 'run it: w starts at [0, 0, 0]', hl=[4])
S.add(A['errT'], '', '', 'errors: −8, −2, −3, −3', c='bad', hl=[6])
S.add(A['lossT'], '', '', 'loss = 21.5', c='bad', hl=[9])
S.add(A['gradT'], '', '', 'grad = −8.5, −5.5, −10.5', c='seen', hl=[7])
S.add(A['neg'], '', '', 'all negative → all weights go up', c='ok', hl=[8])
S.add(A['s1'], '', '', 'step 1: w = 0.85, 0.55, 1.05, loss 6.6', c='ok', hl=[8])
S.add(A['keep'], '', '', 'same loop, 100 times', hl=[5, 6, 7, 8])
S.add(A['turn'], '', '', 'w₂ turns around, goes below zero', c='bad', hl=[8])
S.add(A['done'], '', '', 'step 100: w = 2, −1, 3, loss 0', c='ok', hl=[9, 10])
S.add(A['check'], '', '', '1·2 + 2·3 = 8: first answer ✓', c='ok', hl=[10])
S.add(A['negT'], '', '', 'negative weight: feature pulls answer down', c='bad', hl=[10])
S.add(A['recap'], '', '', 'many features = same loop', c='need', hl=[6, 7, 8])
S.add(A['rp'], '', '', 'predict: X @ w', c='need', hl=[6])
S.add(A['rs'], '', '', 'subtract the answers', c='bad', hl=[6])
S.add(A['rf'], '', '', 'flip: X.T @ err', c='seen', hl=[7])
S.add(A['rst'], '', '', 'step', c='ok', hl=[8])
S.add(A['teaser'], '', '', 'part 4: fits too well', c='need')
S.check()

at = dict(A, wnot=A['wnot'], row0=A['row0'], errT=A['mm'], sub=A['sub'], gradT=A['gradT'], lossT=A['lossT'], prnt=A['prnt'],
          done=A['done'], check=A['check'], negT=A['negT'], rp=A['rp'], rs=A['rs'], rf=A['rf'], rst=A['rst'], flip=A['flip'])
# the p column appears at the matrix multiply; the err column at "Subtract y"
at['errT'] = A['mm']
at['errCol'] = A['errT']

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='weights',
            series='ML, LINE BY LINE', part='PART 03', file='many_features.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'mean', 'np', 'zeros', 'round'], code=code, cmCol=44, codeY=690, codeH=455, codeFs=17, codeLh=32, codeTop=52,
            titles=[dict(t=0, text='Many Features', sub='10 lines of NumPy, one weight per feature'),
                    dict(t=A['recap'], text='Many Features', sub='predict, error, gradient, step', color='#ffb454')],
            steps=S.steps,
            wt=dict(X=X.tolist(), y=y.tolist(), N=N, trace=trace, grad0=grad0, target=[2, -1, 3], printed=printed,
                    run=run, scenes=scenes, at=at, poly=poly))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k in ('task', 'wnot', 'loop', 'run', 's1', 'keep', 'done', 'recap', 'teaser'):
    print(f'  {k:7s} {A[k]:.2f}')
