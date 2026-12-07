"""Helpers for writing a Style 3 build script.

    from s3lib import Words, Steps
    W = Words('words.json')                 # from transcribe.py
    t = W.at("count becomes two")           # start time of that phrase (searches forward from the last match)
    t = W.at("sink is called", after=95)    # or from a given time
    W.show(90, 110)                         # print words with times in a window (to debug a lookup)

    S = Steps(code, view=14)                # view = visible code lines (omit when the code fits, <=16 lines)
    S.add(t, "island 2", "count = 2", "Count becomes 2.", c='need', hl=[21], scroll=9, circ=[(21, "count += 1")])
    S.check()                               # times increasing, circled terms exist, highlighted lines visible
    spec["steps"] = S.steps

Fuzzy matching tolerates ASR spellings ("sync" for "sink", "Lead Chord" for "LeetCode", digits vs number words).
"""
import json, re
from difflib import SequenceMatcher

_NUM = {'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7',
        'eight': '8', 'nine': '9', 'ten': '10', 'eleven': '11', 'twelve': '12', 'thirteen': '13', 'fourteen': '14',
        'fifteen': '15', 'sixteen': '16', 'seventeen': '17', 'eighteen': '18', 'nineteen': '19', 'twenty': '20',
        'thirty': '30', 'forty': '40', 'fifty': '50', 'sixty': '60', 'seventy': '70', 'eighty': '80', 'ninety': '90',
        'hundred': '100', 'thousand': '1000', 'to': '2', 'too': '2', 'for': '4'}


def _norm(w):
    w = re.sub(r"[^a-z0-9']", '', w.lower()).replace("'", '')
    return _NUM.get(w, w)


def _tok(phrase):
    return [t for t in (_norm(w) for w in re.split(r'[\s\-]+', phrase)) if t]


class Words:
    # word pairs the transcriber splits; joined back before matching (time of the first word is kept)
    JOIN = {('lead', 'chord'): 'leetcode', ('lead', 'code'): 'leetcode', ('leet', 'code'): 'leetcode',
            ('lead', 'chords'): 'leetcode', ('lee', 'code'): 'leetcode', ('lead', 'coat'): 'leetcode'}

    def __init__(self, path):
        raw = json.load(open(path))
        self.words, self.norm = [], []
        i = 0
        while i < len(raw):
            n1 = _norm(raw[i][0])
            n2 = _norm(raw[i + 1][0]) if i + 1 < len(raw) else None
            if (n1, n2) in self.JOIN:
                self.words.append([raw[i][0] + ' ' + raw[i + 1][0], raw[i][1]]); self.norm.append(self.JOIN[(n1, n2)]); i += 2
            else:
                self.words.append(raw[i]); self.norm.append(n1); i += 1
        self.cursor = 0

    def _score(self, i, toks):
        """Greedy alignment from word i. A script word may match two joined ASR words ("leetcode" = "lead"+"chord").
        Returns (average similarity, index of the last ASR word used)."""
        r = lambda a, b: SequenceMatcher(None, a, b).ratio()
        n, j, k, tot, last = len(self.norm), i, 0, 0.0, i
        while k < len(toks):
            if j >= n:
                return tot / len(toks), n - 1
            a, w = toks[k], self.norm[j]
            s1 = r(a, w)
            # merges only count when no single word already matches well (stops "3"+"here" from matching "here")
            s2 = s3 = 0
            if j + 1 < n and s1 < 0.8 and r(a, self.norm[j + 1]) < 0.8:
                s2 = r(a, w + self.norm[j + 1])                                      # one script word = two ASR words
                if s2 < 0.75: s2 = 0                                                 # only when the joined spelling is close
            if k + 1 < len(toks) and s1 < 0.8 and r(toks[k + 1], w) < 0.8:
                s3 = r(a + toks[k + 1], w)                                           # two script words = one ASR word
                if s3 < 0.75: s3 = 0
            if s3 > max(s1, s2) + 0.15:
                tot += 2 * s3; last = j; j += 1; k += 2
            elif s2 > s1 + 0.15:
                tot += s2; last = j + 1; j += 2; k += 1
            else:
                tot += s1; last = j; j += 1; k += 1
        return tot / len(toks), last

    def at(self, phrase, after=None, min_score=0.6):
        """Start time of the first occurrence of `phrase` at or after `after` (default: just after the last match)."""
        toks = _tok(phrase)
        start = self.cursor if after is None else next((i for i, (_, t) in enumerate(self.words) if t >= after - 0.05), len(self.words))
        best, best_i, best_last = 0, None, None
        for i in range(start, len(self.words)):
            s, last = self._score(i, toks)
            if s >= 0.86:
                best, best_i, best_last = s, i, last
                break
            if s > best:
                best, best_i, best_last = s, i, last
        if best_i is None or best < min_score:
            near = ' '.join(w for w, _ in self.words[start:start + 25])
            raise ValueError(f'phrase not found: "{phrase}" (best score {best:.2f}) after t={self.words[min(start, len(self.words) - 1)][1]}: {near}')
        self.cursor, self._last = best_i + 1, best_last
        return self.words[best_i][1]

    def end(self, phrase, after=None):
        """Start time of the LAST word of `phrase` (useful to land a beat on the final word)."""
        self.at(phrase, after)
        self.cursor = self._last + 1
        return self.words[self._last][1]

    def show(self, t0=0, t1=1e9):
        print(' '.join(f'{w}[{t}]' for w, t in self.words if t0 <= t <= t1))

    @property
    def duration_hint(self):
        return self.words[-1][1] + 1.0


class Steps:
    """One step per spoken sentence or clause. Each step drives the pill, the label strip and the code panel."""

    def __init__(self, code, view=None):
        self.code, self.view, self.steps = code, view, []

    def add(self, t, label, fact, pill, c='x', hl=(), scroll=None, circ=()):
        if scroll is None:
            scroll = self.steps[-1]['scroll'] if self.steps else 0
        self.steps.append(dict(t=round(t, 2), label=label, fact=fact, pill=pill, c=c, hl=list(hl), scroll=scroll,
                               circ=[dict(line=l, term=term, c=c) for l, term in circ]))
        return self

    def check(self):
        S, L, v = self.steps, self.code, self.view or len(self.code)
        for a, b in zip(S, S[1:]):
            assert a['t'] < b['t'], f"step times not increasing: {a['t']} then {b['t']} ({b['pill']})"
        for s in S:
            for l in s['hl']:
                assert 1 <= l <= len(L), f"highlight line {l} out of range at t={s['t']}"
                sc = s.get('scroll', 0)
                assert sc < l <= sc + v, f"line {l} highlighted but not visible (scroll {sc}, view {v}) at t={s['t']}"
            for ci in s['circ']:
                assert ci['term'] in L[ci['line'] - 1][0], f"circled term {ci['term']!r} not on line {ci['line']} at t={s['t']}"
            assert len(s['pill']) <= 58, f"pill too long ({len(s['pill'])} chars, max 58): {s['pill']!r}"
        return True
