"""Build spec.json for ML, Line by Line - part 13 (activation functions).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, re, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run ----
z = np.array([-1, 3, -2, 1, -3, 5])
relu = lambda s: np.maximum(0, s)
sigmoid = lambda s: 1 / (1 + np.exp(-s))
flat = 3 * (2 * z); bent = 3 * relu(2 * z)
term = [f'{relu(z)} {sigmoid(z).round(2)}', f'{flat} {bent}']
assert term == ['[0 3 0 1 0 5] [0.27 0.95 0.12 0.73 0.05 0.99]', '[ -6  18 -12   6 -18  30] [ 0 18  0  6  0 30]'], term

# ---- times from the voiceover ----
W = Words(words_path)
NUMW = {'zero','one','two','three','four','five','six','seven','eight','nine','ten','twelve','eighteen','thirty'}
def numbers_after(t, n=6, skip=0.0):
    """times of the next n spoken number words (not 'minus') at or after t"""
    out = []
    for w, tt in W.words:
        if tt >= t + skip and re.sub(r'[^a-z]', '', w.lower()) in NUMW:
            out.append(tt)
            if len(out) == n: break
    assert len(out) == n
    return out
def word_after(word, t):
    for w, tt in W.words:
        if tt >= t and re.sub(r'[^a-z]', '', w.lower()) == word: return tt
    raise ValueError(word)

A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('sc', 'perceptron gave these six scores'), ('stack', 'Stack straight lines'), ('bend', 'Only a bend lets'),
        ('l1', 'Line one, import'), ('l2', 'Line two, z'), ('l3', 'Line three, def relu'), ('l4', 'Line four, return'),
        ('maxi', 'Np dot maximum compares'), ('neg', 'A negative score becomes'), ('pos', 'A positive score passes'),
        ('l5', 'Line five, def sigmoid'), ('l6', 'Line six, return one'), ('expl', 'Np dot exp is'), ('big', 'Big positive scores'),
        ('bign', 'big negative scores'), ('half', 'a score of zero lands'),
        ('l7', 'Line seven, flat'), ('stack2', 'That is two straight lines'), ('l8', 'Line eight, bent'), ('same', 'The same stack'),
        ('l9', 'Line nine prints'), ('l10', 'Line ten prints'), ('run', 'Now run it'),
        ('s1', 'The score minus one'), ('s2', 'The score three'), ('s3', 'The score minus two'), ('s4', 'The score one'),
        ('s5', 'The score minus three'), ('s6', 'The score five'),
        ('st', 'Now the stack'), ('flat0', 'Flat is'), ('six', 'That is six times z'), ('bent0', 'Bent is'), ('every', 'Every negative score'),
        ('recap', 'So the recap'), ('r1', 'R E L U cuts'), ('r2', 'sigmoid squeezes'), ('r3', 'either one puts'), ('teaser', 'In part fourteen')]:
    A[key] = W.at(phrase)
zt = numbers_after(A['sc'] + 0.9, 6)
fl = numbers_after(A['flat0'], 6); bt = numbers_after(A['bent0'], 6)
assert fl[-1] < A['six'] + 1 and bt[-1] < A['every'], (fl, bt)
ev = []
for i, k in enumerate(['s1', 's2', 's3', 's4', 's5', 's6']):
    ts = A[k]; tand = word_after('and', ts + 0.3)
    ev.append(dict(ts=ts, tr=tand - 0.7, tg=tand + 0.35, z=int(z[i]), r=int(relu(z)[i]), g=round(float(sigmoid(z)[i]), 2)))
assert all(e['ts'] < e['tr'] < e['tg'] for e in ev)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["z = np.array([-1, 3, -2, 1, -3, 5])", ""],
        ["def relu(s):", ""],
        ["    return np.maximum(0, s)", ""],
        ["def sigmoid(s):", ""],
        ["    return 1 / (1 + np.exp(-s))", ""],
        ["flat = 3 * (2 * z)", ""],
        ["bent = 3 * relu(2 * z)", ""],
        ["print(relu(z), sigmoid(z).round(2))", ""],
        ["print(flat, bent)", ""]]
assert [l[0] for l in code] == open('../../code/part-13-activation-functions.py').read().rstrip('\n').split('\n')

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'a neuron gives a score', c='need')
S.add(A['sc'], '', '', 'six scores from part 12', c='x')
S.add(A['stack'], '', '', 'straight + straight = straight', c='seen')
S.add(A['bend'], '', '', 'only a bend learns more', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'z: the six scores', c='x', hl=[2])
S.add(A['l3'], '', '', 'ReLU: a function of one score', c='ok', hl=[3])
S.add(A['l4'], '', '', 'np.maximum(0, s)', c='ok', hl=[4])
S.add(A['maxi'], '', '', 'keep the bigger of 0 and s', c='x', hl=[4])
S.add(A['neg'], '', '', 'negative score becomes 0', c='need', hl=[4])
S.add(A['pos'], '', '', 'positive score passes through', c='ok', hl=[4])
S.add(A['l5'], '', '', 'sigmoid: the other bend', c='need', hl=[5])
S.add(A['l6'], '', '', '1 / (1 + np.exp(-s))', c='need', hl=[6])
S.add(A['expl'], '', '', 'np.exp: the exponential', c='x', hl=[6])
S.add(A['big'], '', '', 'big positive: near 1', c='ok', hl=[6])
S.add(A['bign'], '', '', 'big negative: near 0', c='x', hl=[6])
S.add(A['half'], '', '', 'score 0 lands at exactly 0.5', c='seen', hl=[6])
S.add(A['l7'], '', '', 'flat: scale by 2, then by 3', c='seen', hl=[7])
S.add(A['stack2'], '', '', 'two straight lines stacked', c='seen', hl=[7])
S.add(A['l8'], '', '', 'bent: the same stack with ReLU', c='ok', hl=[8])
S.add(A['same'], '', '', 'a bend in the middle', c='ok', hl=[8])
S.add(A['l9'], '', '', 'print ReLU and sigmoid of z', c='ok', hl=[9])
S.add(A['l10'], '', '', 'print flat and bent', c='ok', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[9])
for i, (k, v) in enumerate(zip(['s1','s2','s3','s4','s5','s6'], z)):
    e = ev[i]
    S.add(e['ts'], '', '', f'score {int(v)}', c='x' if v < 0 else 'need', hl=[9])
    S.add(e['tr'], '', '', f'ReLU: {e["r"]}', c='ok', hl=[3, 4])
    S.add(e['tg'], '', '', f'sigmoid: {e["g"]}', c='need', hl=[5, 6])
S.add(A['st'], '', '', 'now the stack', c='seen', hl=[10])
S.add(A['flat0'], '', '', 'flat = 6 * z, still a line', c='seen', hl=[7])
S.add(A['six'], '', '', 'just steeper', c='seen', hl=[7])
S.add(A['bent0'], '', '', 'bent: negatives gone', c='ok', hl=[8])
S.add(A['every'], '', '', 'no longer a straight line', c='ok', hl=[8])
S.add(A['recap'], '', '', 'cut, squeeze, bend', c='need', hl=[3, 4, 5, 6])
S.add(A['r1'], '', '', 'ReLU cuts the negatives', c='ok', hl=[3, 4])
S.add(A['r2'], '', '', 'sigmoid squeezes into 0..1', c='need', hl=[5, 6])
S.add(A['r3'], '', '', 'a bend in the score', c='seen', hl=[8])
S.add(A['teaser'], '', '', 'part 14: a forward pass', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='activation',
            series='ML, LINE BY LINE', part='PART 13', file='activation.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'maximum', 'exp', 'round', 'relu', 'sigmoid', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=11, codeLh=27, codeTop=52,
            titles=[dict(t=0, text='Activation Functions', sub='10 lines of NumPy, the bend in a neuron'),
                    dict(t=A['recap'], text='Activation Functions', sub='cut, squeeze, bend', color='#ffb454')],
            steps=S.steps,
            sp=dict(z=z.tolist(), zt=zt, ev=ev, fl=fl, bt=bt, flat=flat.tolist(), bent=bent.tolist(), term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
