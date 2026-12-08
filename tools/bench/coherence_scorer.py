#!/usr/bin/env python3
"""F16-141 long-horizon coherence scorer (A-127 class, extended).

Descends from the F16-011 probe scorer v2 (~/src/gufo-f16-bench/longgen/
probe_longgen.py): period-based loop_coverage, lexical_ratio against
/usr/share/dict/words, whitespace_ratio. F16-141 additions:
- CLI/driver framing lines are stripped before scoring (a leading
  '[Model Load]:' line and a trailing 'Generated N tokens ...' footer
  are harness output, not model output).
- Localization is filed for every non-CLEAN verdict: the first repeated
  word-4gram (earlier index, repeat index) and, when a suffix period
  loop explains the tail, the loop period and the word index where
  that loop starts.
Verdicts: DEGENERATED if garbage>0.05 or loop>0.50 or d4<0.30 or
lexical<0.50 or ws>0.45; DEGRADED if garbage>0.01 or loop>0.25 or
d4<0.60 or late_repeat>0.50 or lexical<0.80 or ws>0.30; else CLEAN.
Lexical gate skipped when fewer than 20 Latin words of len>=3.
An empty output scores DEGENERATED with words=0; a driver must file
that as LOAD_FAIL when the run log shows a load error (see
 docs/internal/COHERENCE_GRADING.md) -- the scorer grades text only.
"""
import json, re, sys
from collections import Counter

DICT = set()
try:
    for line in open('/usr/share/dict/words', encoding='utf-8', errors='replace'):
        DICT.add(line.strip().lower())
except FileNotFoundError:
    pass

def clean(text):
    lines = [l for l in text.splitlines()
             if not l.startswith('[Model Load]:') and not l.startswith('Generated ')]
    return '\n'.join(lines)

def ngrams(ws, n):
    return [tuple(ws[i:i+n]) for i in range(len(ws)-n+1)] if len(ws) >= n else []

def garbage(ws, text):
    bad = 0
    for w in ws:
        if '\ufffd' in w or any(ord(c) < 32 and c not in '\n\t' for c in w):
            bad += 1
        elif len(w) > 2 and not any(c.isalpha() for c in w) and not re.fullmatch(r'[0-9.,;:!?%()\[\]\"\'\-/]+', w):
            bad += 1
    nonprint = sum(1 for c in text if ord(c) < 32 and c not in '\n\t\r')
    return bad / max(len(ws), 1), nonprint / max(len(text), 1)

def loop_coverage(ws):
    best, bestp, beststart = 0.0, None, None
    n = len(ws)
    for p in range(1, 33):
        if n <= p:
            break
        i = n - 1
        while i - p >= 0 and ws[i] == ws[i-p]:
            i -= 1
        cov = (n - 1 - i) / n
        if cov > best:
            best, bestp, beststart = cov, p, i + 1
    return best, bestp, beststart

def first_repeated_4gram(ws):
    seen = {}
    for i in range(len(ws) - 3):
        g = tuple(ws[i:i+4])
        if g in seen:
            return [seen[g], i]
        seen[g] = i
    return None

def lexical(ws):
    latin, cjk, ok = 0, 0, 0
    for w in ws:
        if any('\u4e00' <= c <= '\u9fff' for c in w):
            cjk += 1
            continue
        core = re.sub(r'^[^A-Za-z]+|[^A-Za-z]+$', '', w)
        if len(core) < 3 or not core.isalpha():
            continue
        latin += 1
        lw = core.lower()
        if lw in DICT or lw.rstrip('s') in DICT or (lw.endswith("'s") and lw[:-2] in DICT):
            ok += 1
    return (ok / latin if latin else None), latin, (cjk / max(len(ws), 1))

def score(path):
    text = clean(open(path, encoding='utf-8', errors='replace').read())
    ws = text.split()
    g_ratio, np_ratio = garbage(ws, text)
    g4 = ngrams(ws, 4)
    d4 = len(set(g4)) / max(len(g4), 1)
    loop_cov, loop_p, loop_start = loop_coverage(ws)
    half = len(ws) // 2
    first4 = set(ngrams(ws[:half], 4))
    late = ngrams(ws[half:], 4)
    late_rep = sum(1 for g in late if g in first4) / max(len(late), 1) if late else 0.0
    lex, latin_n, cjk_r = lexical(ws)
    ws_ratio = sum(1 for c in text if c.isspace()) / max(len(text), 1)
    lex_gate = lex if (lex is not None and latin_n >= 20) else 1.0
    if g_ratio > 0.05 or loop_cov > 0.50 or d4 < 0.30 or lex_gate < 0.50 or ws_ratio > 0.45:
        verdict = 'DEGENERATED'
    elif g_ratio > 0.01 or loop_cov > 0.25 or d4 < 0.60 or late_rep > 0.50 or lex_gate < 0.80 or ws_ratio > 0.30:
        verdict = 'DEGRADED'
    else:
        verdict = 'CLEAN'
    return dict(words=len(ws), chars=len(text), garbage_ratio=round(g_ratio, 4),
                nonprint_ratio=round(np_ratio, 4), distinct_4gram_ratio=round(d4, 4),
                loop_coverage=round(loop_cov, 4), loop_period=loop_p,
                loop_start_word=loop_start, late_repeat_ratio=round(late_rep, 4),
                first_repeated_4gram=first_repeated_4gram(ws),
                lexical_ratio=(round(lex, 4) if lex is not None else None),
                latin_words=latin_n, cjk_ratio=round(cjk_r, 4),
                whitespace_ratio=round(ws_ratio, 4), verdict=verdict)

if __name__ == '__main__':
    fixture, path = sys.argv[1], sys.argv[2]
    r = score(path)
    r['fixture'] = fixture
    print(json.dumps(r, ensure_ascii=False))
