"""Screen frozen OCR blocks for a plausible answer-bearing field. No options or answers."""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ocr_sufficiency_replay'))
from rule import reason, words

FILLER=set('video scene clip character main appear following show shown first last current part segment title screen author depict image information different specific following happen event'.split())
DIRECTION=re.compile(r'\b(left|right|upward|downward|horizontal|vertical|clockwise|counterclockwise|north|south|east|west|top|bottom)\w*\b|[↑↓←→]',re.I)
TIME=re.compile(r'\b\d{1,2}[:.]\d{1,2}\b|\b\d+\s*(?:s|sec|seconds?|min|minutes?|hours?)\b',re.I)
CARDINAL=re.compile(r'(?<!\w)\d+(?:[.,]\d+)?(?!\w)|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b',re.I)
def gate(question,blocks):
    prior=reason(question,blocks)
    if prior!='keep':
        return False,prior
    q=question.lower(); qw=words(q)
    frames=defaultdict(list)
    for b in blocks:
        frames[b['frame']].append(b['text'])
    texts=[' '.join(lines) for _,lines in sorted(frames.items())]
    ww=[words(t)-FILLER for t in texts]
    if re.search(r'(?:what|which) direction|clockwise or counter',q):
        ok=any(DIRECTION.search(t) for t in texts)
        return bool(ok),'direction_present' if ok else 'missing_direction'
    if re.search(r'how much time|remaining time|time (?:left|remaining)|what time|how long',q):
        ok=any(TIME.search(t) for t in texts)
        return bool(ok),'time_present' if ok else 'missing_time'
    if re.search(r'how many|number of',q):
        # A shown count or several distinct named instances can support counting.
        # Dates or percentages alone do not give a count of objects.
        ok=any(CARDINAL.search(re.sub(r'\b(?:19|20)\d\d\b|\d+(?:\.\d+)?\s*%', '',t)) and w&qw for t,w in zip(texts,ww))
        if not ok and len({tuple(sorted(w-qw)) for w in ww if w&qw and w-qw})<2:
            return False,'missing_count_evidence'
    if re.search(r'(?:what|which|correct|chronological) (?:is the )?(?:order|sequence)|in (?:which|what) order',q):
        # Distinct time anchors must point to distinct concepts in the stem.
        anchors=[w&qw for w in ww if w&qw]
        if not any(a-b and b-a for j,a in enumerate(anchors) for b in anchors[j+1:]):
            return False,'missing_distinct_order_anchors'
        return True,'distinct_order_anchors'
    # A repeated subject alone cannot fill an unspecified answer field.
    # Require a new word with semantic content, or a number, on a source canvas.
    if not any(any((len(t)>=3 or t.isdigit()) for t in w-qw) for w in ww):
        return False,'subject_only'
    return True,'additional_content'
