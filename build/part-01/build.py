"""Build spec.json for ML, Line by Line - part 01 (gradient descent).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- real run (the trace drives every number on the stage) ----
xs, ys, N = [1, 2, 3, 4], [3, 5, 7, 9], 1000
x, y = np.array(xs, float), np.array(ys, float)

def run(lr, steps):
    w = b = 0.0
    tr, grads = [[w, b, float(np.mean((w * x + b - y) ** 2))]], []
    for _ in range(steps):
        err = w * x + b - y
        dw, db = 2 * np.mean(err * x), 2 * np.mean(err)
        grads.append((float(dw), float(db)))
        w -= lr * dw; b -= lr * db
        tr.append([float(w), float(b), float(np.mean((w * x + b - y) ** 2))])
    return tr, grads

trace, grads = run(0.05, N)
boom, _ = run(0.2, 5)
assert trace[0][2] == 41 and grads[0] == (-35, -12)
assert (round(trace[1][0], 4), round(trace[1][1], 4), round(trace[1][2], 1)) == (1.75, 0.6, 1.1)
assert round(trace[2][2], 2) == 0.04 and (round(trace[N][0], 2), round(trace[N][1], 2)) == (2.0, 1.0)
assert round(boom[1][2]) == 224

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('pts', 'x is one'), ('model', 'The model is a straight line'),
        ('params', 'called the parameters'), ('guess', 'You could guess'), ('mult', 'But every new parameter'),
        ('slope', 'the model follows the slope'), ('gd', 'That is called gradient descent'),
        ('imp', 'The first line imports'), ('arr', 'np dot array writes down'), ('wb', 'w and b start at zero'),
        ('lr', 'is the learning rate'), ('loop', 'Now the for loop'), ('colP', 'computes the prediction'),
        ('colErr', 'is the prediction minus the right answer'), ('grad', 'The next two lines are the gradients'),
        ('mse', 'The loss here is the mean squared error'), ('update', 'The last line is gradient descent'),
        ('s1', 'Watch step one'), ('loss41', 'The loss is'), ('dw', 'd w is minus'), ('both', 'Both are negative'),
        ('jump', 'jumps to'), ('falls', 'the loss falls'), ('s2', 'After step two'), ('shrink', 'The steps shrink'),
        ('prnt', 'At the end print shows'), ('c1', 'Two times one'), ('c2', 'Two times four'),
        ('fits', 'Every point sits on the line'), ('recap', 'So learning is a prediction'),
        ('nn', 'Neural networks'), ('teaser', 'In part two')]:
    A[key] = W.at(phrase)
A['check'] = [A['c1'], A['c2']]
A['lossChip'] = None

scenes = {'hook': [0, A['task']], 'task': [A['task'], A['guess']], 'guess': [A['guess'], A['imp']],
          'numpy': [A['imp'], A['arr']], 'main': [A['arr'], A['teaser']], 'teaser': [A['teaser'], duration]}
seg = [dict(t0=0.6, t1=A['task'] - 0.6, s0=0, s1=N, log=True),
       dict(t0=A['task'], t1=A['task'] + 0.01, s0=0, s1=0),
       dict(t0=A['jump'], t1=A['jump'] + 1.4, s0=0, s1=1),
       dict(t0=A['s2'], t1=A['s2'] + 1.0, s0=1, s1=2),
       dict(t0=A['shrink'], t1=A['shrink'] + 4.5, s0=2, s1=N, log=True)]
right = [dict(t=A['arr'], mode='state'), dict(t=A['grad'], mode='bowl'), dict(t=A['s1'], mode='run'),
         dict(t=A['shrink'], mode='curve'), dict(t=A['prnt'], mode='term'), dict(t=A['recap'], mode='loop')]

code = [["import numpy as np", ""],
        ["x = np.array([1, 2, 3, 4])", ""],
        ["y = np.array([3, 5, 7, 9])", ""],
        ["w, b = 0.0, 0.0", ""],
        ["lr = 0.05", ""],
        ["for step in range(1000):", ""],
        ["    p = w * x + b", "# prediction"],
        ["    err = p - y", "# error"],
        ["    dw = 2 * np.mean(err * x)", "# gradient for w"],
        ["    db = 2 * np.mean(err)", "# gradient for b"],
        ["    w -= lr * dw; b -= lr * db", "# step downhill"],
        ["print(round(w, 2), round(b, 2))", ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', '4 points: x → y')
S.add(A['model'], '', '', 'model: a straight line')
S.add(A['params'], '', '', 'w and b = the parameters')
S.add(A['guess'], '', '', 'guess: 100 × 100 = 10,000 lines', c='need')
S.add(A['mult'], '', '', '×100 for every new parameter', c='bad')
S.add(A['slope'], '', '', 'follow the slope downhill', c='ok')
S.add(A['imp'], '', '', 'NumPy: arrays + math on whole arrays', hl=[1])
S.add(A['arr'], '', '', 'x = inputs, y = right answers', hl=[2, 3])
S.add(A['wb'], '', '', 'start: a flat line', hl=[4])
S.add(A['lr'], '', '', 'lr = how big each step is', hl=[5])
S.add(A['loop'], '', '', 'train 1000 times', hl=[6])
S.add(A['colP'], '', '', 'all 4 predictions at once', hl=[7])
S.add(A['colErr'], '', '', 'error = prediction − answer', hl=[8])
S.add(A['grad'], '', '', 'gradient: which way is uphill', hl=[9, 10])
S.add(A['mse'], '', '', 'loss = mean squared error', hl=[9, 10])
S.add(A['update'], '', '', 'step against the gradient', c='ok', hl=[11])
S.add(A['s1'], '', '', 'step 1: errors −3, −5, −7, −9', hl=[7, 8])
S.add(A['loss41'], '', '', 'loss = 41', c='bad', hl=[7, 8])
S.add(A['dw'], '', '', 'dw = −35, db = −12', hl=[9, 10])
S.add(A['both'], '', '', 'both negative → both grow', c='ok', hl=[9, 10])
S.add(A['jump'], '', '', 'w = 1.75, b = 0.6', hl=[11])
S.add(A['falls'], '', '', 'loss 41 → 1.1', c='ok', hl=[11])
S.add(A['s2'], '', '', 'step 2: loss 0.04', c='ok', hl=[7, 8, 9, 10, 11])
S.add(A['shrink'], '', '', 'smaller gradient → smaller steps', hl=[6, 7, 8, 9, 10, 11])
S.add(A['prnt'], '', '', 'print → 2.0 1.0', hl=[12])
S.add(A['fits'], '', '', 'every point on the line', c='ok', hl=[12])
S.add(A['recap'], '', '', 'predict → error → gradient → step', hl=[7, 8, 9, 10, 11])
S.add(A['nn'], '', '', 'the same loop trains neural networks', hl=[6, 7, 8, 9, 10, 11])
S.add(A['teaser'], '', '', 'part 2: lr too big → loss explodes', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='linefit',
            series='ML, LINE BY LINE', part='PART 01', file='gd_reel.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'mean', 'np'], code=code, cmCol=34, codeY=690, codeH=455, codeFs=19, codeLh=32, codeTop=52,
            titles=[dict(t=0, text='Gradient Descent', sub='12 lines of NumPy, a line that learns'),
                    dict(t=A['recap'], text='Gradient Descent', sub='predict, error, gradient, step', color='#ffb454')],
            steps=S.steps,
            lf=dict(xs=xs, ys=ys, N=N, trace=trace, boom=boom, grad1=[int(g) for g in grads[0]],
                    scenes=scenes, steps=seg, right=right, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k in ('task', 'imp', 's1', 'prnt', 'teaser'):
    print(f'  {k:7s} {A[k]:.2f}')
