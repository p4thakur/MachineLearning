"""Build spec.json for ML, Line by Line - part 02 (learning rate).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- real runs ----
xs, ys, N = [1, 2, 3, 4], [3, 5, 7, 9], 20
x, y = np.array(xs, float), np.array(ys, float)
LRS = [0.001, 0.05, 0.2]

def run(lr, steps):
    w = b = 0.0
    tr = [[w, b, float(np.mean((w * x + b - y) ** 2))]]
    for _ in range(steps):
        err = w * x + b - y
        dw, db = 2 * np.mean(err * x), 2 * np.mean(err)
        w -= lr * dw; b -= lr * db
        tr.append([float(w), float(b), float(np.mean((w * x + b - y) ** 2))])
    return tr

runs = [run(lr, N) for lr in LRS]
printed = [f"{r[N][2]:.3g}" for r in runs]
assert printed == ['20.9', '0.0075', '2.41e+16']
assert round(runs[0][1][0], 3) == 0.035 and round(runs[0][1][2], 1) == 39.6
assert round(runs[1][1][0], 2) == 1.75 and round(runs[1][1][2], 1) == 1.1
assert round(runs[2][1][0], 6) == 7 and round(runs[2][1][2]) == 224
assert round(runs[2][2][0], 6) == -9.4 and round(runs[2][2][2]) == 1229

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('pts', 'x is one'), ('model', 'The model is the line'),
        ('lrdef', 'The learning rate'), ('three', 'train the same line three times'),
        ('imp', 'The first line imports'), ('arr', 'np dot array writes down'), ('outer', 'Now the outer for loop'),
        ('l1', 'zero point zero zero one'), ('l2', 'zero point zero five'), ('l3', 'and zero point two'),
        ('own', 'Each one gets'), ('inside', 'Inside it'), ('inner', 'The inner for loop'),
        ('four', 'These four lines'), ('err', 'The error'), ('dwp', 'the gradient d w'), ('minus', 'Minus equals'),
        ('scaled', 'scaled by L R'), ('only', 'That scale is the only'), ('after', 'After the loop'),
        ('mean', 'np dot mean'), ('prnt', 'And print shows'),
        ('sm', 'Start with the small one'), ('sm1', 'After step one'), ('smTiny', 'The steps are tiny'),
        ('sm20', 'After twenty steps'), ('head', 'It is heading the right way'),
        ('mid', 'Now zero point zero five'), ('mid1', 'After step one'), ('mid20', 'After twenty steps'),
        ('land', 'It landed'), ('big', 'Now zero point two'), ('big1', 'After step one'),
        ('past', 'The step was so big'), ('l224', 'The loss is two hundred'), ('big2', 'After step two'),
        ('ever', 'Every step overshoots'), ('big20', 'After twenty steps'),
        ('recap', 'So the learning rate'), ('tsmall', 'Too small'), ('tbig', 'Too big'), ('tright', 'Just right'),
        ('teaser', 'In part three')]:
    A[key] = W.at(phrase)

seg = [[dict(t0=A['sm1'], t1=A['sm1'] + 1.2, s0=0, s1=1), dict(t0=A['sm20'], t1=A['sm20'] + 2.5, s0=1, s1=N)],
       [dict(t0=A['mid1'], t1=A['mid1'] + 1.2, s0=0, s1=1), dict(t0=A['mid20'], t1=A['mid20'] + 2.5, s0=1, s1=N)],
       [dict(t0=A['big1'], t1=A['big1'] + 1.2, s0=0, s1=1), dict(t0=A['big2'], t1=A['big2'] + 1.2, s0=1, s1=2),
        dict(t0=A['big20'], t1=A['big20'] + 3.0, s0=2, s1=N)]]
tagT = [A['sm20'] + 2.5, A['land'], A['ever'] + 1.5]
doneT = [A['sm20'] + 2.6, A['mid20'] + 2.6, A['big20'] + 3.1]
scenes = {'cols': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["x = np.array([1, 2, 3, 4])", ""],
        ["y = np.array([3, 5, 7, 9])", ""],
        ["for lr in [0.001, 0.05, 0.2]:", ""],
        ["    w, b = 0.0, 0.0", ""],
        ["    for step in range(20):", ""],
        ["        err = w * x + b - y", ""],
        ["        dw = 2 * np.mean(err * x)", ""],
        ["        db = 2 * np.mean(err)", ""],
        ["        w -= lr * dw; b -= lr * db", ""],
        ["    loss = np.mean((w * x + b - y) ** 2)", ""],
        ['    print(lr, f"{loss:.3g}")', ""]]

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'same 4 points: x → y')
S.add(A['model'], '', '', 'model: y = w·x + b')
S.add(A['lrdef'], '', '', 'lr = how big each step is', c='need')
S.add(A['three'], '', '', 'same line, 3 learning rates', c='need')
S.add(A['imp'], '', '', 'NumPy: arrays + math on whole arrays', hl=[1])
S.add(A['arr'], '', '', 'x = inputs, y = right answers', hl=[2, 3])
S.add(A['outer'], '', '', 'one full run per learning rate', hl=[4])
S.add(A['inside'], '', '', 'every run starts from a flat line', hl=[5])
S.add(A['inner'], '', '', 'train 20 steps', hl=[6])
S.add(A['four'], '', '', 'same loop as part 1', hl=[7, 8, 9, 10])
S.add(A['minus'], '', '', 'step = lr × gradient', c='ok', hl=[10])
S.add(A['only'], '', '', 'lr is the only thing that changes', c='need', hl=[4, 10])
S.add(A['after'], '', '', 'loss after 20 steps', hl=[11])
S.add(A['prnt'], '', '', 'print: lr next to its loss', hl=[12])
S.add(A['sm'], '', '', 'lr 0.001: tiny steps', hl=[4])
S.add(A['sm1'], '', '', 'step 1: w = 0.035, loss 41 → 39.6', hl=[10])
S.add(A['sm20'], '', '', 'step 20: loss 20.9, still crawling', c='bad', hl=[11])
S.add(A['mid'], '', '', 'lr 0.05 (part 1)', hl=[4])
S.add(A['mid1'], '', '', 'step 1: w = 1.75, loss 1.1', c='ok', hl=[10])
S.add(A['mid20'], '', '', 'step 20: loss 0.0075', c='ok', hl=[11])
S.add(A['big'], '', '', 'lr 0.2', hl=[4])
S.add(A['big1'], '', '', 'step 1: w = 7 (answer is 2), loss 224', c='bad', hl=[10])
S.add(A['past'], '', '', 'overshoot: worse than the start (41)', c='bad', hl=[10])
S.add(A['big2'], '', '', 'step 2: w = −9.4, loss 1,229', c='bad', hl=[10])
S.add(A['ever'], '', '', 'each step overshoots further', c='bad', hl=[7, 8, 9, 10])
S.add(A['big20'], '', '', 'step 20: loss 2.41e16', c='bad', hl=[11, 12])
S.add(A['recap'], '', '', 'learning rate = step size', c='need', hl=[4, 10])
S.add(A['tsmall'], '', '', 'too small: crawl', c='x', hl=[4])
S.add(A['tbig'], '', '', 'too big: overshoot, explode', c='bad', hl=[4])
S.add(A['tright'], '', '', 'just right: land', c='ok', hl=[4])
S.add(A['teaser'], '', '', 'part 3: many features, w is a vector', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='lrates',
            series='ML, LINE BY LINE', part='PART 02', file='lr_reel.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'mean', 'np'], code=code, cmCol=44, codeY=690, codeH=455, codeFs=19, codeLh=32, codeTop=52,
            titles=[dict(t=0, text='Learning Rate', sub='12 lines of NumPy, three step sizes'),
                    dict(t=A['recap'], text='Learning Rate', sub='too small, just right, too big', color='#ffb454')],
            steps=S.steps,
            lr=dict(xs=xs, ys=ys, N=N, lrs=LRS, tags=['too small', 'just right', 'too big'], tagT=tagT, doneT=doneT,
                    printed=printed, runs=runs, scenes=scenes, seg=seg, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k in ('task', 'imp', 'sm', 'mid', 'big', 'recap', 'teaser'):
    print(f'  {k:7s} {A[k]:.2f}')
