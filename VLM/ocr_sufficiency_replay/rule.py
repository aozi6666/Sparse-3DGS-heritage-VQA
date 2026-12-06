"""A conservative, label-blind veto on the frozen OCR prompt; never rewrites evidence."""
import re

FUNCTION = set("""a an the of and or to at on in for as with by from is are was were be been have has had will can could would should do does did it its this that these those what which who whom whose why how where when then after before according video following option options shown visible screen people person""".split())

def words(s):
    parts=re.findall(r"[a-z]+|\d+(?:\.\d+)?",s.lower().replace("'s","").replace("’s",""))
    return {p.rstrip('s') if len(p)>4 and p.endswith('s') and not p.endswith('ss') else p
            for p in parts if p not in FUNCTION and (len(p)>1 or p.isdigit())}

def reason(question, blocks):
    if not blocks:return 'empty'
    q=question.lower()
    lines=[b['text'] for b in blocks]
    qwords=words(q)
    if re.search(r'\bhow often\b|\bhow frequently\b',q):
        interval=re.compile(r'\b(?:every|each|per|twice|once|daily|weekly)\b|\b\d+(?:\.\d+)?\s*(?:s|sec|min|seconds?|minutes?|hours?)\b',re.I)
        # Multiple fragments at one frame do not establish repeated occurrences.
        if len({b['frame'] for b in blocks})<2 and not any(interval.search(s) for s in lines):
            return 'single_observation_frequency'
    direction=re.search(r'\b(after|before)\s+(?:the\s+)?(.+?)(?:\?|$)',q)
    if direction:
        target=words(direction[2]); numbered=[]
        for b in blocks:
            m=re.match(r'^\s*(\d{1,3})\s*[.)：:]\s*(.+)',b['text'])
            if m:numbered.append((int(m[1]),b['frame'],words(m[2])))
        matched={n for n,f,w in numbered if w and w<=target}
        if len(matched)==1 and len({n for n,_,_ in numbered})>=2:
            n=next(iter(matched)); step=1 if direction[1]=='after' else -1
            if not any(m==n+step and (g-f)*step>0 for a,f,_ in numbered if a==n for m,g,_ in numbered):
                return 'missing_adjacent_number'
    # A title copied from the question can still localize a visual observation.
    # Allow it when the question explicitly asks about appearance or localization.
    locator=re.search(r'\b(colou?r|icon|wearing|position|where|logo|look like|located)\b',q)
    if not locator and all(not (words(s)-qwords) for s in lines):
        return 'only_repeats_question'
    return 'keep'
