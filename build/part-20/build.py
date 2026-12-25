"""Build spec.json for ML, Line by Line - part 20 (embeddings).

  ../../.venv/bin/python build.py words.json voice.wav     (then render with engine/render.py)
"""
import json, subprocess, sys, pathlib
import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parents[2] / 'engine'
sys.path.insert(0, str(ENGINE))
from s3lib import Words, Steps

words_path, audio = sys.argv[1], sys.argv[2]
duration = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', audio]))

# ---- the real run (same as code/part-20-embeddings.py) ----
E = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
pairs = [(0, 1), (2, 3)]
dist = lambda i, j: np.linalg.norm(E[i] - E[j])
out = [f'{round(dist(0, 1), 2)} {round(dist(0, 2), 2)}']
trace = [E.tolist()]
for step in range(30):
    for i, j in pairs:
        diff = E[i] - E[j]
        E[i] -= 0.1 * diff
        E[j] += 0.1 * diff
    trace.append(E.tolist())
out.append(f'{round(dist(0, 1), 2)} {round(dist(0, 2), 2)}')
assert out == ['1.41 2.0', '0.0 1.41'], out
assert np.allclose(trace[1][0], [.9, .1]) and np.allclose(trace[1][1], [.1, .9])
v = dict(E=trace, names=['cat', 'dog', 'king', 'queen'], pairs=pairs)

# ---- times from the voiceover ----
W = Words(words_path)
A = {}
seq = [('task', 'Here is the task'), ('words', 'Four words'), ('pairsTog', 'Cat and dog show up together'), ('kq', 'So do king and queen'),
       ('good', 'A good embedding'), ('pull', 'Can the pairs pull'), ('l1', 'Line one, import'), ('l2', 'Line two, E'),
       ('arr', 'np dot array writes'), ('r0', 'cat at one'), ('r1', 'Dog at zero'), ('r2', 'King at minus one'), ('r3', 'Queen at zero'),
       ('l3', 'Line three lists'), ('l4', 'Line four is'), ('l5', 'Line five prints'), ('l6', 'Line six repeats'), ('l7', 'Line seven takes'),
       ('l8', 'Line eight, diff'), ('l9', 'Line nine'), ('l10', 'Line ten'), ('l11', 'Line eleven'), ('run', 'Now run it'),
       ('d1', 'First the distances'), ('ck', 'Cat to king is two'), ('step1', 'Step one, cat and dog'), ('gap', 'The gap, diff'),
       ('catmoves', 'Cat moves from'), ('dogmoves', 'Dog moves from'), ('fifth', 'The two words are now'), ('every', 'Every step shrinks'),
       ('after', 'After thirty steps'), ('kq2', 'King and queen sit together'), ('printout', 'The printout'), ('outCK', 'Cat to king, one point four one'),
       ('recap', 'So the recap'), ('rc1', 'an embedding is'), ('rc2', 'and training pulls'), ('teaser', "you'll see tokenization")]
for kk, pp in seq: A[kk] = W.at(pp)
A['rows'] = [A['r0'], A['r1'], A['r2'], A['r3']]
ks = [k for k, _ in seq]
for a_, b_ in zip(ks, ks[1:]): assert A[a_] < A[b_], (a_, b_, A[a_], A[b_])
A['r1_'] = A['rc1']; A['r2_'] = A['rc2']
scenes = {'main': [0, A['recap']], 'recap': [A['recap'], A['teaser']], 'teaser': [A['teaser'], duration]}
# recap rows use r1/r2 keys in the stage
A_stage = dict(A); A_stage['r1'] = A['rc1']; A_stage['r2'] = A['rc2']
A_stage['rows'] = A['rows']
# the row-name anchors r0..r3 would clash with r1/r2 above, so keep them only in 'rows'
A_stage['r_dog'] = A['r1']

code = [l.rstrip('\n') for l in open('../../code/part-20-embeddings.py')]
code = [[l.split('  # ')[0], ('# ' + l.split('  # ')[1]) if '  # ' in l else ''] for l in code if l != '']
assert len(code) == 11

S = Steps(code)
S.add(0.01, '', '', '', )
S.add(A['task'], '', '', 'four words, one point each', c='need')
S.add(A['pairsTog'], '', '', 'cat+dog go together, king+queen too', c='ok')
S.add(A['good'], '', '', 'partners close, the rest far', c='ok')
S.add(A['pull'], '', '', 'can the pairs pull points into place?', c='bad')
S.add(A['l1'], '', '', 'numpy, as always', hl=[1])
S.add(A['l2'], '', '', 'E: the table of vectors', c='need', hl=[2])
S.add(A['l3'], '', '', 'pairs: cat+dog, king+queen', c='ok', hl=[3])
S.add(A['l4'], '', '', 'dist: length of the gap', c='need', hl=[4])
S.add(A['l5'], '', '', 'print the distances before', c='x', hl=[5])
S.add(A['l6'], '', '', '30 passes', c='ok', hl=[6])
S.add(A['l7'], '', '', 'take each pair i, j', c='ok', hl=[7])
S.add(A['l8'], '', '', 'diff: the gap between the words', c='need', hl=[8])
S.add(A['l9'], '', '', 'E[i] steps toward E[j]', c='ok', hl=[9])
S.add(A['l10'], '', '', 'E[j] steps toward E[i]', c='ok', hl=[10])
S.add(A['l11'], '', '', 'print the distances after', c='x', hl=[11])
S.add(A['run'], '', '', 'run it', hl=[2])
S.add(A['d1'], '', '', 'before: cat-dog 1.41, cat-king 2', c='x', hl=[5])
S.add(A['step1'], '', '', 'step one, cat and dog', c='need', hl=[7])
S.add(A['gap'], '', '', 'diff = (1, -1)', c='need', hl=[8])
S.add(A['catmoves'], '', '', 'cat moves toward dog', c='ok', hl=[9])
S.add(A['dogmoves'], '', '', 'dog moves toward cat', c='ok', hl=[10])
S.add(A['fifth'], '', '', 'gap 1.13: a fifth closer', c='ok', hl=[6])
S.add(A['every'], '', '', 'every step: the same fifth', c='ok', hl=[6])
S.add(A['after'], '', '', 'after 30 steps', c='x', hl=[6])
S.add(A['printout'], '', '', 'the printout', hl=[11])
S.add(A['recap'], '', '', 'a table of vectors, pulled together', c='need')
S.add(A['rc1'], '', '', 'embedding: one vector per word', c='x', hl=[2])
S.add(A['rc2'], '', '', 'training: pull partners closer', c='ok', hl=[9, 10])
S.add(A['teaser'], '', '', 'part 21: tokenization', c='bad')
S.check()

spec = dict(fps=30, duration=round(duration, 2), blur=4, engine='mlreel.html', kind='embed',
            series='ML, LINE BY LINE', part='PART 20', file='embeddings.py', lang='python', handle='p4prateek.tech',
            fns=['array', 'norm', 'range', 'round', 'print', 'np', 'dist'], code=code, cmCol=28, codeY=690, codeH=470, codeFs=11, codeLh=24, codeTop=48,
            titles=[dict(t=0, text='Embeddings', sub='11 lines of NumPy, words as vectors'),
                    dict(t=A['recap'], text='Embeddings', sub='one vector per word, pulled together', color='#ffb454')],
            steps=S.steps,
            sp=dict(v=v, term=out, scenes=scenes, at=A_stage))
json.dump(spec, open('spec.json', 'w'))
print('spec.json written, duration', round(duration, 2), 's,', len(S.steps), 'steps')
