"""Build spec.json for ML, Line by Line - part 19 (momentum and Adam).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-19-momentum-adam.py) ----
H = np.array([1., 20.]); paths = {}; out = []
for kind, lr in (("plain", 0.09), ("momentum", 0.04), ("adam", 0.8)):
    p, v, s = np.array([10., 1.]), np.zeros(2), np.zeros(2); tr = [p.tolist()]
    for t in range(1, 21):
        d = H * p
        if kind == "plain": step = d
        elif kind == "momentum": v = 0.7 * v + d; step = v
        else:
            v = 0.7 * v + 0.3 * d; s = 0.999 * s + 0.001 * d ** 2
            step = v / (1 - 0.7 ** t) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
        p = p - lr * step; tr.append(p.tolist())
    paths[kind] = tr; out.append(f'{kind} {np.round((p ** 2 * H).sum() / 2, 2)}')
assert out == ['plain 1.15', 'momentum 0.0', 'adam 0.01'], out
assert np.allclose(paths['plain'][1], [9.1, -.8]) and np.allclose(paths['momentum'][1], [9.6, .2]) and np.allclose(paths['adam'][1], [9.2, .2], atol=1e-6)
v = dict(paths=paths, lr=dict(plain=0.09, momentum=0.04, adam=0.8))

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq = [('task', 'Here is the task'), ('start', 'and we start at'), ('plainProb', 'Plain steps have a problem'), ('remember', 'What if the ball remembered'),
       ('l1', 'Line one, import'), ('l2', 'Line two loops'), ('nmP', 'plain, zero point zero nine'), ('nmM', 'Momentum, zero point zero four'),
       ('nmA', 'Adam, zero point eight'), ('l3', 'Line three puts'), ('l4', 'Line four repeats'), ('l5', 'Line five, d'),
       ('l6', 'Lines six and seven'), ('l8', 'Lines eight to ten'), ('l11', 'Lines eleven to fourteen'), ('div', 'The step divides'),
       ('l15', 'Line fifteen'), ('l16', 'Line sixteen'), ('run', 'Now run it'), ('plain1', 'Plain, step one'), ('flip', 'Y flipped sign'),
       ('plain2', 'Next step, it flips'), ('mom1', 'Momentum, step one'), ('mom2', 'Step two'), ('adam1', 'Adam, step one'),
       ('after', 'After twenty steps'), ('printout', 'the printout'), ('outP', 'plain, loss one point'), ('outM', 'Momentum, zero'),
       ('outA', 'Adam, zero point zero one'), ('recap', 'So the recap'), ('r1', 'momentum adds up'), ('r2', 'Adam divides'),
       ('r3', 'and both glide'), ('teaser', 'In part twenty')]
for kk, pp in seq: A[kk] = W.at(pp)
A['nm'] = [A['nmP'], A['nmM'], A['nmA']]
for a_, b_ in zip([k for k, _ in seq], [k for k, _ in seq][1:]): assert A[a_] < A[b_], (a_, b_, A[a_], A[b_])
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [l.rstrip('\n') for l in open('../../code/part-19-momentum-adam.py')]
code = [[l, ""] for l in code if l != '']
assert len(code) == 16

S = Steps(code)
S.add(0.01, '', '', '', )
S.add(A['task'], '', '', 'a ravine: steep across, flat along', c='need')
S.add(A['plainProb'], '', '', 'plain steps zigzag wall to wall', c='bad')
S.add(A['remember'], '', '', 'what if the ball remembered?', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'three optimizers, each with an L R', c='need', hl=[2])
S.add(A['l3'], '', '', 'p starts at (10, 1); v, s = zeros', c='x', hl=[3])
S.add(A['l4'], '', '', '20 steps, t counts from 1', c='ok', hl=[4])
S.add(A['l5'], '', '', 'd: the slope', c='need', hl=[5])
S.add(A['l6'], '', '', 'plain: the step is just d', c='bad', hl=[6, 7])
S.add(A['l8'], '', '', 'momentum: v remembers old slopes', c='need', hl=[8, 9, 10])
S.add(A['l11'], '', '', 'adam: running averages v and s', c='ok', hl=[11, 12, 13, 14])
S.add(A['div'], '', '', 'step = v / sqrt(s)', c='ok', hl=[14])
S.add(A['l15'], '', '', 'move p by L R times the step', c='ok', hl=[15])
S.add(A['l16'], '', '', 'print the loss', c='ok', hl=[16])
S.add(A['run'], '', '', 'run it: start (10, 1), loss 60', hl=[3])
S.add(A['plain1'], '', '', 'plain, step 1', c='bad', hl=[6, 7])
S.add(A['flip'], '', '', 'y flips sign', c='bad', hl=[15])
S.add(A['mom1'], '', '', 'momentum, step 1', c='need', hl=[8, 9, 10])
S.add(A['mom2'], '', '', 'step 2: picking up speed', c='need', hl=[9])
S.add(A['adam1'], '', '', 'adam, step 1: same size both ways', c='ok', hl=[11, 12, 13, 14])
S.add(A['after'], '', '', 'after 20 steps', c='x', hl=[4])
S.add(A['printout'], '', '', 'the printout', hl=[16])
S.add(A['outP'], '', '', 'plain: loss 1.15', c='bad', hl=[16])
S.add(A['outM'], '', '', 'momentum: loss 0', c='need', hl=[16])
S.add(A['outA'], '', '', 'adam: loss 0.01', c='ok', hl=[16])
S.add(A['recap'], '', '', 'momentum adds, Adam divides', c='need')
S.add(A['r1'], '', '', 'momentum: add up the slopes', c='need', hl=[8, 9, 10])
S.add(A['r2'], '', '', 'Adam: divide by their size', c='ok', hl=[11, 12, 13, 14])
S.add(A['r3'], '', '', 'both glide, plain zigzags', c='ok', hl=[15])
S.add(A['teaser'], '', '', 'part 20: embeddings', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='ravine',
            series='ML, LINE BY LINE', part='PART 19', file='momentum_adam.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'zeros', 'sqrt', 'range', 'round', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Momentum and Adam', sub='16 lines of NumPy, smarter steps'),
                    dict(t=A['recap'], text='Momentum and Adam', sub='remember the slopes, scale the steps', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=out, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
