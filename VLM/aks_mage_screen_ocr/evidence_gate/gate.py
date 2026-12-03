"""Conservative, question-only routing. Never edits the text sent to the model."""
import re

STOP = set("who what which of the a an are is was were be been have has had would could should can does did do where how why when many much in on to by at as with for from and or it they she he his their her this that following shown shows show video scene character main according about during first last beginning end introductory shot number options option statement statements correct incorrect appears following order based mentioned".split())
UNITS = r"\b(?:\d+(?:[.,]\d+)*\s*(?:%|km|kg|cm|mm|meters?|kilograms?|seconds?|minutes?|years?|million|billion|dollars?|points?|days?|hours?)\b|\d+(?:\.\d+)?%|\d{1,2}:\d{2}\b)"
REL = r"\b(?:wife|husband|daughter|son|mother|father|sister|brother|friend|colleague|partner|married)\b"
OPINION = r"\b(?:believe|think|agree|disagree|doubt|prefer|favorite|favourite|love|best|rated?|recommend)\b|\d+(?:\.\d+)?\s*/\s*10"
def words(s):
    return set(re.findall(r"[a-z]{3,}",s.lower())) - STOP

def decide(question,text,duration):
    q=question.lower()
    query=words(q)
    start=bool(re.search(r'\b(?:introductory shot|opening shot|at the beginning|at the start)\b',q))
    end=bool(re.search(r'\b(?:closing shot|at the very end|at the end of the video)\b',q))
    lines=[]
    for line in text.lower().splitlines():
        match=re.fullmatch(r'\[(\d+(?:\.\d+)?)s\] (.+)',line)
        if not match:
            raise ValueError(f'Unexpected OCR line: {line}')
        time=float(match[1])
        window=min(30., duration*.1)
        if (not start or time<=window) and (not end or time>=duration-window):
            lines.append(match[2])
    if not lines:
        return False,'empty_or_outside_window'
    def hit(line):
        return bool(query & words(line))
    if re.search(r'\b(?:first place|winner|won the race)\b',q):
        # Require explicit winner/rank and a named entity in the same local segment.
        ok=any(re.search(r'\b(?:winner|1st|first place|rank 1)\s*[:|.-]?\s+[a-z]{2,}\b',line) for line in lines)
        return ok,'rank_binding'
    if re.search(r'\b(?:relationship|related to)\b',q):
        return any(re.search(REL,l) and hit(l) for l in lines),'relationship_binding'
    if re.search(r'\b(?:prefer\w*|view of|opinion|think about|attitude)\b',q):
        return any(re.search(OPINION,l) and hit(l) for l in lines),'evaluation_binding'
    if re.search(r'\b(?:how many|how much|how long|how far|how heavy|what percentage|how old)\b',q):
        # Demand a local entity-number association. Timestamp prefixes were removed.
        for line in lines:
            for part in re.split(r'\s*\|\s*',line):
                if hit(part) and re.search(r'\d',part):
                    return True,'numeric_binding'
            for a,b in zip(line.split('|'),line.split('|')[1:]):
                if (hit(a) and re.search(UNITS,b)) or (hit(b) and re.search(UNITS,a)):
                    return True,'numeric_binding'
        return False,'numeric_binding'
    return any(hit(l) for l in lines),'content_overlap'
