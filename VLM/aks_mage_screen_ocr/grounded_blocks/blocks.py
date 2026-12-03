"""Select grounded screen text before adding it to the unchanged multimodal prompt."""
import re
from statistics import median
from difflib import SequenceMatcher

STOP=set("the what when where how why which with this that from seen shown video following options option according events event into during after before person main character first last beginning opening introductory shot end based many much kind does about scene visible have press presses actually happens takes place people than then there their these they are for and who order sequence time remaining left number".split())
ORD=dict(first='1st',second='2nd',third='3rd',fourth='4th')
def tokens(text):
    return set(re.findall(r"[a-z0-9]+",text.lower()))-STOP

def rect(line):
    xs,ys=zip(*line['box'])
    return [min(xs),min(ys),max(xs),max(ys)]

def union(boxes):
    return [fn(b[i] for b in boxes) for i,fn in enumerate((min,min,max,max))]

def make_rows(lines):
    groups=[]
    for line in sorted(lines,key=lambda l:rect(l)[1]):
        txt=line['text'].strip()
        if line['score']<.8 or not re.search(r'\w',txt) or re.search(r'<\||\|>|__PRACTICAL_',txt):
            continue
        x,y,r,b=rect(line)
        center=(b+y)/2
        matches=[g for g in groups if abs(center-median(v[0] for v in g))<=.55*min(b-y,median(v[1] for v in g))]
        if len(matches)>1: continue
        if not matches: groups.append([])
        (matches[0] if matches else groups[-1]).append((center,b-y,line))
    result=[]
    for group in groups:
        cells=[]
        for _,_,line in sorted(group,key=lambda v:rect(v[2])[0]):
            box=rect(line)
            if cells and box[0]-rect(cells[-1])[2]>4*median(rect(c)[3]-rect(c)[1] for c in [*cells,line]):
                result.append(cells)
                cells=[]
            cells.append(line)
        if cells: result.append(cells)
    return result

def normal(s):
    return re.sub(r'[^a-z0-9]+','',s.lower())

def candidates(question,frames,fps,duration):
    q=question.lower()
    words=tokens(q)
    keys=set(re.findall(r'\b(?:press(?:es|ing)?|key|button)\s+["\x27]?([a-z0-9])\b',q))
    seq=bool(re.search(r'\border\b|sequence|how many.*(?:clips|segments|chapters)',q))
    counting=bool(re.search(r'how many.*(?:clips|segments|chapters)',q))
    ranking=bool(re.search(r'first place|winner|won the race',q))
    perspective=bool(re.search(r'prefer|attitude|view of|relationship',q))
    numeric=bool(re.search(r'how (?:many|much|far|long)|what percentage|how heavy',q))
    clock=bool(re.search(r'\btime\b|clock',q))
    ordinals={v for k,v in ORD.items() if k in words or re.search(r'\b'+k+r'\b',q)}
    for frame,(slot,lines) in frames.items():
        t=frame/fps
        window=min(30,duration*.1)
        if re.search('opening shot|introductory shot|at the beginning',q) and t>window: continue
        if re.search('closing shot|at the very end|at the end of the video',q) and t<duration-window: continue
        rows=make_rows(lines)
        for row in rows:
            parts=[c['text'].strip() for c in row]
            s=' | '.join(parts)
            local=tokens(s)
            overlap={w for w in words&local if len(w)>=3}
            box=union([rect(c) for c in row])
            strength=0
            if ranking:
                if re.search(r'(?:^|\|)\s*(?:1st|winner|rank\s*1|1)\s*[:|.-]\s*[a-z]{2,}',s,re.I):
                    strength=5
            elif keys:
                if any(p.lower() in keys for p in parts) and len(local-keys)>0: strength=5
            elif counting:
                # Paired title and series identifier must be vertically adjacent and left-aligned.
                if re.search(r'season\s*\d+.*episode\s*\d+|(?:chapter|part|segment)\s*\d+',s,re.I):
                    height=box[3]-box[1]
                    above=[]
                    for other in rows:
                        b=union([rect(c) for c in other])
                        if 0<=box[1]-b[3]<=height*2 and abs(b[0]-box[0])<=height and any(re.search('[A-Za-z]{3}',c['text']) for c in other):
                            above.append(other)
                    if len(above)==1:
                        row=above[0]+row
                        s=' | '.join(c['text'].strip() for c in row)
                        strength=5
            elif numeric:
                if clock and ordinals&local and re.search(r'\d+[:.]\d+',s): strength=5
                elif overlap and re.search(r'\d+(?:[.,]\d+)?\s*(?:%|kg\b|km\b|million\b|seconds?\b|minutes?\b)',s,re.I): strength=4
            elif perspective:
                if overlap and re.search(r'\b(?:believe|prefer|favorite|wife|husband|daughter|mother|father|think)\b',s,re.I): strength=3
            elif overlap:
                strength=min(4,len(overlap)) + int(seq)
            if strength:
                yield strength,dict(frame=frame,slot=slot,time=round(t,2),text=s,
                    box=union([rect(c) for c in row]),cells=[dict(text=c['text'],box=rect(c)) for c in row])

def select(question,frames,fps,duration,tok):
    selected=[]
    def render(rows):
        return '\n'.join(f"[{r['time']:.1f}s, canvas {r['slot']+1}] {r['text']}" for r in sorted(rows,key=lambda r:(r['frame'],r['box'][1])))
    for score,r in sorted(candidates(question,frames,fps,duration),key=lambda v:(-v[0],v[1]['frame'])):
        key=normal(r['text'])
        if any(re.findall(r'\d+',p['text'])==re.findall(r'\d+',r['text']) and SequenceMatcher(None,normal(p['text']),key).ratio()>=.9 for p in selected):
            continue
        if len(tok.encode(render(selected+[r]),add_special_tokens=False).ids)<=256:
            selected.append(r)
    return render(selected),sorted(selected,key=lambda r:r['frame'])
