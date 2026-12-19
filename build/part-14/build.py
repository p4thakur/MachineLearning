"""Build spec.json for ML, Line by Line - part 14 (forward pass of a tiny network, XOR).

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
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[1, 1], [1, 1]]); b1 = np.array([0, -1]); W2 = np.array([1, -2])
s = X @ W1 + b1; h = np.maximum(0, s); y = h @ W2
assert y.tolist() == [0, 1, 1, 0] and h.tolist() == [[0, 0], [1, 0], [1, 0], [2, 1]]
term = [str(h.tolist()), str(y)]
assert term == ['[[0, 0], [1, 0], [1, 0], [2, 1]]', '[0 1 1 0]'], term

# ---- times from the voiceover ----
W = Words(words_path)
def word_after(word, t):
    for w, tt in W.words:
        if tt >= t and re.sub(r'[^a-z]', '', w.lower()) == word: return tt
    raise ValueError(word)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('z00', 'Zero and zero gives zero'), ('z01', 'Zero and one gives one'), ('z10', 'One and zero gives one'),
        ('z11', 'And one and one gives zero'), ('noline', 'No single straight'), ('tiny', 'But a tiny network'),
        ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, W'), ('l4', 'Line four, b'), ('l5', 'Line five, W'),
        ('l6', 'Line six, s'), ('atsign', 'The at sign multiplies'), ('l7', 'Line seven, h'), ('hold', 'Now h holds'), ('l8', 'Line eight, y'),
        ('l9', 'Line nine prints'), ('l10', 'Line ten prints'), ('run', 'Now run it'),
        ('t11', 'Take the switches'), ('hid1', 'The first hidden neuron'), ('hid2', 'The second hidden'), ('s11', 'So s is two and one'),
        ('pos', 'Both are positive'), ('then8', 'Then line eight'), ('c11', 'One and one gives zero. Correct'),
        ('t00', 'Now zero and zero'), ('s00', 'S is zero and minus one'), ('cut', 'R E L U cuts the minus one'), ('h00', 'So h is zero and zero'),
        ('nobend', 'Without that bend'), ('t01', 'Zero and one gives h'), ('t10', 'One and zero gives the same'),
        ('allfour', 'All four answers'), ('xor', 'That is X O R'),
        ('recap', 'So the recap'), ('r1', 'a forward pass multiplies'), ('r2', 'bends with'), ('r3', 'does it all again'), ('teaser', 'In part fifteen')]:
    A[key] = W.at(phrase)
A['nobend'] = W.at('Without that bend', after=A['h00'])
A['r3'] = W.at('does it all again', after=A['recap'])
tab = [A['z00'], A['z01'], A['z10'], A['z11']]
# example events (tin: switches shown, ts: s shown, th: after relu, ty: output)
t = A['t11']; e1 = dict(tin=t, ts=A['s11'] + 1.0, th=word_after('two', A['pos'] + 1.5) , ty=word_after('zero', A['then8'] + 1))
e2 = dict(tin=A['t00'], ts=A['s00'] + 1.3, th=A['h00'] + .5, ty=word_after('zero', A['h00'] + 1.2) - 0.3)
e3 = dict(tin=A['t01'], ts=A['t01'] + .5, th=word_after('equal', A['t01']) + .3, ty=word_after('one', A['t01'] + 1.5))
e4 = dict(tin=A['t10'], ts=A['t10'] + .4, th=word_after('same', A['t10']) + .3, ty=word_after('again', A['t10']) - .2)
ev = []
for i, e in enumerate([e2, e3, e4, e1]):  # example order in X is 00, 01, 10, 11; speech order is 11, 00, 01, 10
    pass
speech = [(3, e1), (0, e2), (1, e3), (2, e4)]
for i, e in speech:
    e.update(x=X[i].tolist(), s=s[i].tolist(), h=h[i].tolist(), y=int(y[i]))
    ev.append(e)
ev.sort(key=lambda e: e['tin'])
for e in ev: assert e['tin'] < e['ts'] < e['th'] < e['ty'], e
# results chips: sorted by X order (00, 01, 10, 11) at the spoken "zero, one, one, zero"
nums = []
for w, tt in W.words:
    if tt >= A['allfour'] + .5 and re.sub(r'[^a-z]', '', w.lower()) in ('zero', 'one'):
        nums.append(tt)
        if len(nums) == 4: break
assert len(nums) == 4 and nums[-1] < A['xor'] + 1
res = nums
EVX = sorted(ev, key=lambda e: (e['x'][0], e['x'][1]))
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])", ""],
        ["W1 = np.array([[1, 1], [1, 1]])", ""],
        ["b1 = np.array([0, -1])", ""],
        ["W2 = np.array([1, -2])", ""],
        ["s = X @ W1 + b1", ""],
        ["h = np.maximum(0, s)", ""],
        ["y = h @ W2", ""],
        ["print(h.tolist())", ""],
        ["print(y)", ""]]
assert [l[0] for l in code] == open('../../code/part-14-forward-pass.py').read().rstrip('\n').split('\n')

S = Steps(code)
S.add(0.01, '', '', '')
S.add(A['task'], '', '', 'XOR: one switch on, not both', c='need')
S.add(A['z00'], '', '', '0 and 0 gives 0', c='x')
S.add(A['z01'], '', '', '0 and 1 gives 1', c='ok')
S.add(A['z10'], '', '', '1 and 0 gives 1', c='ok')
S.add(A['z11'], '', '', '1 and 1 gives 0', c='x')
S.add(A['noline'], '', '', 'no single line separates them', c='seen')
S.add(A['tiny'], '', '', '2 hidden neurons + 1 output', c='ok')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: the four switch pairs', c='x', hl=[2])
S.add(A['l3'], '', '', 'W1: inputs to hidden', c='x', hl=[3])
S.add(A['l4'], '', '', 'b1: a bias per hidden neuron', c='need', hl=[4])
S.add(A['l5'], '', '', 'W2: hidden to output', c='seen', hl=[5])
S.add(A['l6'], '', '', 's = X @ W1 + b1', c='x', hl=[6])
S.add(A['atsign'], '', '', '@ multiplies the whole table', c='x', hl=[6])
S.add(A['l7'], '', '', 'relu: keep positive, cut the rest', c='ok', hl=[7])
S.add(A['hold'], '', '', 'h: the hidden values', c='ok', hl=[7])
S.add(A['l8'], '', '', 'same multiply, hidden to output', c='seen', hl=[8])
S.add(A['l9'], '', '', 'print h', c='ok', hl=[9])
S.add(A['l10'], '', '', 'print y', c='ok', hl=[10])
S.add(A['run'], '', '', 'run it, one row at a time', hl=[6])
S.add(A['t11'], '', '', 'switches 1 and 1', c='x', hl=[2])
S.add(A['hid1'], '', '', '1*1 + 1*1 + 0 = 2', c='x', hl=[6])
S.add(A['hid2'], '', '', '1*1 + 1*1 - 1 = 1', c='x', hl=[6])
S.add(A['s11'], '', '', 's = 2 and 1', c='need', hl=[6])
S.add(A['pos'], '', '', 'both positive: relu keeps them', c='ok', hl=[7])
S.add(e1['th'], '', '', 'h = 2 and 1', c='ok', hl=[7])
S.add(A['then8'], '', '', '2*1 + 1*(-2) = 0', c='seen', hl=[8])
S.add(A['c11'], '', '', '1 and 1 gives 0: correct', c='ok', hl=[10])
S.add(A['t00'], '', '', 'switches 0 and 0', c='x', hl=[2])
S.add(A['s00'], '', '', 's = 0 and -1', c='need', hl=[6])
S.add(A['cut'], '', '', 'relu cuts -1 to 0', c='ok', hl=[7])
S.add(A['h00'], '', '', 'h = 0 and 0, y = 0', c='ok', hl=[7, 8])
S.add(A['nobend'], '', '', 'no bend: y = 2, wrong', c='bad', hl=[7])
S.add(A['t01'], '', '', '0 and 1: h = 1, 0, y = 1', c='ok', hl=[7, 8])
S.add(A['t10'], '', '', '1 and 0: same h, y = 1', c='ok', hl=[7, 8])
S.add(A['allfour'], '', '', 'all four: 0 1 1 0', c='ok', hl=[9, 10])
S.add(A['xor'], '', '', 'XOR, solved', c='need', hl=[10])
S.add(A['recap'], '', '', 'multiply, bias, bend, repeat', c='need', hl=[6, 7, 8])
S.add(A['r1'], '', '', 'weights and a bias', c='x', hl=[6])
S.add(A['r2'], '', '', 'relu bends', c='ok', hl=[7])
S.add(A['r3'], '', '', 'then the next layer', c='seen', hl=[8])
S.add(A['teaser'], '', '', 'part 15: backpropagation', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='network',
            series='ML, LINE BY LINE', part='PART 14', file='forward_pass.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'maximum', 'tolist', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=11, codeLh=27, codeTop=52,
            titles=[dict(t=0, text='Forward Pass', sub='10 lines of NumPy, a tiny network solves XOR'),
                    dict(t=A['recap'], text='Forward Pass', sub='multiply, add, bend, repeat', color='#ffb454')],
            steps=S.steps,
            sp=dict(ev=ev, evx=EVX, res=res, tab=tab, term=term, scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
