"""Build spec.json for ML, Line by Line - part 11 (naive Bayes spam filter).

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
X = np.array([[1,1,0,0],[1,0,0,0],[1,1,0,1],[0,0,1,1],[0,0,1,0],[0,1,1,1]])
y = np.array([1,1,1,0,0,0])
spam, ham = X[y == 1], X[y == 0]
ps = (spam.sum(axis=0) + 1) / (spam.sum() + 4)
ph = (ham.sum(axis=0) + 1) / (ham.sum() + 4)
new = [0, 3]
s = np.log(0.5) + np.log(ps[new]).sum()
h = np.log(0.5) + np.log(ph[new]).sum()
term = str(np.round(1 / (1 + np.exp(h - s)), 2))
assert term == '0.73', term
assert spam.sum(axis=0).tolist() == [3,2,0,1] and ham.sum(axis=0).tolist() == [0,1,3,2]
assert np.allclose(ps, [.4,.3,.1,.2]) and np.allclose(ph, [.1,.2,.4,.3])
assert round(s, 2) == -3.22 and round(h, 2) == -4.2 and round(h - s, 2) == -0.98
scores = dict(s=round(float(s), 2), h=round(float(h), 2), gap=round(float(h - s), 2), ps='0.04', hs='0.015')

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
for key, phrase in [
        ('task', 'Here is the task'), ('dict', 'Six emails'), ('lab', 'Three emails are spam'), ('newm', 'A new email arrives'),
        ('idea', 'The idea'), ('l1', 'Line one, import'), ('l2', 'Line two, X'), ('l3', 'Line three, y'),
        ('l4', 'Line four, spam'), ('ymask', 'Y double equals one'), ('yz', 'Y double equals zero'),
        ('l5', 'Line five, p s'), ('axis', 'Axis zero adds'), ('plus1', 'Plus one gives'), ('divide', 'Then divide by spam'),
        ('l6', 'Line six does'), ('l7', 'Line seven, new'), ('l8', 'Line eight, s equals'), ('prior', 'Zero point five is the prior'),
        ('whylog', 'Why logs'), ('l9', 'Line nine is'), ('l10', 'Line ten prints'), ('run', 'Now run it'),
        ('insp', 'In spam, free appears'), ('addone', 'Add one to each'), ('divs', 'Divide by ten, and the spam'),
        ('inham', 'In ham, free appears'), ('addone2', 'Add one: one, two'), ('divham', 'Divide by ten: zero point one'),
        ('newe', 'Now the new email'), ('asspam', 'As spam'), ('asham', 'As ham'), ('inlogs', 'In logs, s is'),
        ('gap', 'The gap, h minus s'), ('fin', 'The final print'), ('recap', 'So the recap'),
        ('r1', 'count the words in each'), ('r2', 'add one, divide'), ('r3', 'add up the logs'), ('r4', 'compare the two'),
        ('teaser', 'In part twelve')]:
    A[key] = W.at(phrase)
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}

code = [["import numpy as np", ""],
        ["X = np.array([[1,1,0,0],[1,0,0,0],[1,1,0,1],[0,0,1,1],[0,0,1,0],[0,1,1,1]])", ""],
        ["y = np.array([1,1,1,0,0,0])", ""],
        ["spam, ham = X[y == 1], X[y == 0]", ""],
        ["ps = (spam.sum(axis=0) + 1) / (spam.sum() + 4)", ""],
        ["ph = (ham.sum(axis=0) + 1) / (ham.sum() + 4)", ""],
        ["new = [0, 3]", ""],
        ["s = np.log(0.5) + np.log(ps[new]).sum()", ""],
        ["h = np.log(0.5) + np.log(ph[new]).sum()", ""],
        ["print(np.round(1 / (1 + np.exp(h - s)), 2))", ""]]
assert [l[0] for l in code] == open('../../code/part-11-naive-bayes.py').read().rstrip('\n').split('\n')

S = Steps(code)
S.add(0.01, '', '', '', )
S.add(A['task'], '', '', 'is the new email spam?', c='need')
S.add(A['dict'], '', '', '6 emails, 4 words', c='x')
S.add(A['lab'], '', '', '3 spam, 3 ham (normal mail)', c='seen')
S.add(A['newm'], '', '', 'new email: free + lunch', c='ok')
S.add(A['idea'], '', '', 'count words, make probabilities', c='need')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'X: one row per email', c='x', hl=[2])
S.add(A['l3'], '', '', 'y: 1 = spam, 0 = ham', c='need', hl=[3])
S.add(A['l4'], '', '', 'split the rows by label', c='seen', hl=[4])
S.add(A['ymask'], '', '', 'y == 1: mask picks spam rows', c='need', hl=[4])
S.add(A['yz'], '', '', 'y == 0: mask picks ham rows', c='x', hl=[4])
S.add(A['l5'], '', '', 'ps: chance of each word in spam', c='seen', hl=[5])
S.add(A['axis'], '', '', 'axis=0: add down each column', c='x', hl=[5])
S.add(A['plus1'], '', '', '+ 1: no word has zero chance', c='ok', hl=[5])
S.add(A['divide'], '', '', 'divide by total + 4: probabilities', c='need', hl=[5])
S.add(A['l6'], '', '', 'ph: the same for ham', c='x', hl=[6])
S.add(A['l7'], '', '', 'new: columns of free and lunch', c='ok', hl=[7])
S.add(A['l8'], '', '', 's: spam score, in logs', c='need', hl=[8])
S.add(A['prior'], '', '', 'prior: half our mail is spam', c='seen', hl=[8])
S.add(A['whylog'], '', '', 'add logs, do not multiply', c='ok', hl=[8])
S.add(A['l9'], '', '', 'h: the same for ham', c='x', hl=[9])
S.add(A['l10'], '', '', 'two log scores -> chance of spam', c='ok', hl=[10])
S.add(A['run'], '', '', 'run it', hl=[5])
S.add(A['insp'], '', '', 'spam counts: 3 2 0 1', c='need', hl=[5])
S.add(A['addone'], '', '', '+ 1: 4 3 1 2', c='ok', hl=[5])
S.add(A['divs'], '', '', 'ps: 0.4 0.3 0.1 0.2', c='need', hl=[5])
S.add(A['inham'], '', '', 'ham counts: 0 1 3 2', c='x', hl=[6])
S.add(A['addone2'], '', '', '+ 1: 1 2 4 3', c='ok', hl=[6])
S.add(A['divham'], '', '', 'ph: 0.1 0.2 0.4 0.3', c='x', hl=[6])
S.add(A['newe'], '', '', 'new email: free + lunch', c='ok', hl=[7])
S.add(A['asspam'], '', '', 'spam: 0.5 x 0.4 x 0.2 = 0.04', c='need', hl=[8])
S.add(A['asham'], '', '', 'ham: 0.5 x 0.1 x 0.3 = 0.015', c='x', hl=[9])
S.add(A['inlogs'], '', '', 's = -3.22, h = -4.2', c='seen', hl=[8, 9])
S.add(A['gap'], '', '', 'h - s = -0.98', c='ok', hl=[10])
S.add(A['fin'], '', '', 'chance of spam: 0.73', c='ok', hl=[10])
S.add(A['recap'], '', '', 'count, +1, log, compare', c='need', hl=[5, 8, 10])
S.add(A['r1'], '', '', 'count words per class', c='seen', hl=[5])
S.add(A['r2'], '', '', '+ 1, divide: probabilities', c='x', hl=[5])
S.add(A['r3'], '', '', 'add up the logs', c='ok', hl=[8])
S.add(A['r4'], '', '', 'compare the two scores', c='need', hl=[10])
S.add(A['teaser'], '', '', 'part 12: one neuron', c='need')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='bayes',
            series='ML, LINE BY LINE', part='PART 11', file='bayes.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'sum', 'log', 'exp', 'round', 'print', 'np'], code=code, cmCol=44, codeY=690, codeH=420, codeFs=11, codeLh=27, codeTop=52,
            titles=[dict(t=0, text='Naive Bayes', sub='10 lines of NumPy, a spam filter from counts'),
                    dict(t=A['recap'], text='Naive Bayes', sub='count, +1, log, compare', color='#ffb454')],
            steps=S.steps,
            sp=dict(X=X.tolist(), y=y.tolist(), words=['free', 'win', 'meeting', 'lunch'],
                    sc=[3,2,0,1], sp1=[4,3,1,2], sp=['0.4','0.3','0.1','0.2'], hc=[0,1,3,2], hp1=[1,2,4,3], hp=['0.1','0.2','0.4','0.3'],
                    scores=scores, term=[term], scenes=scenes, at=A))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
for k_, v in A.items(): print(f'  {k_:9s}', f'{v:.2f}')
