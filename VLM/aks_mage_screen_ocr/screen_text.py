"""Select whole OCR neighbourhoods without reading answer choices or annotations."""
import re
from statistics import median

STOP = set("a an the are is was were be will would has had of at in on by it to and or for from as with does do did how what which when where who why video according shown following screen".split())

def terms(text):
    return set(re.findall(r"[^\W_]+",text.casefold())) - STOP

def geometry(line):
    xs,ys=zip(*line['box'])
    return min(xs),min(ys),max(xs),max(ys)

def select_text(observations, question, fps, tokenizer):
    """Rank short spatially coherent blocks, then return them in source time order."""
    query=terms(question)
    numeric=bool(re.search(r'\b(how (many|much|long|far|heavy)|time|score|percent\w*|weight|distance|year|number|date|cost|price|when)\b',question,re.I))
    pool=[]
    for frame,lines in observations:
        clean=[l for l in lines if l['score']>=.80 and l['text'] and not re.search(r'<\||\|>|__PRACTICAL_',l['text'])]
        if not clean:continue
        boxes=[geometry(l) for l in clean]
        height=max(1,median(b-t for _,t,_,b in boxes))
        for j,(x,y,r,b) in enumerate(boxes):
            related=[]
            for k,(left,top,right,bottom) in enumerate(boxes):
                dx=max(0,left-r,x-right)
                dy=max(0,top-b,y-bottom)
                # Same row (scoreboard), or a neighbouring line in the same column.
                horizontal=abs((y+b-top-bottom)/2)<=height*.8 and dx<=10*height
                vertical=min(r,right)>max(x,left) and dy<=1.3*height
                if horizontal or vertical:
                    related.append((dx+dy+abs((top+bottom-y-b)/2),k))
            ids=sorted(k for _,k in sorted(related)[:4])
            block=' | '.join(dict.fromkeys(clean[k]['text'] for k in ids))
            key=' '.join(re.findall(r'\w+|[^\w\s]',block.casefold()))
            if not key or not any(c.isalnum() for c in key):continue
            hit=len(terms(block)&query)
            score=(hit,int(numeric and any(c.isdigit() for c in block)),clean[j]['score'])
            pool.append((score,frame,block,key,ids))
    ranked=sorted(pool,key=lambda c:c[0],reverse=True)
    picked=[];seen=set();used={}
    def render(items):
        return '\n'.join(f'[{f/fps:.1f}s] {s}' for f,s,_ in sorted(items))
    for _,f,text,key,ids in ranked:
        if key in seen or set(ids)&used.get(f,set()):continue
        trial=picked+[(f,text,ids)]
        if len(tokenizer.encode(render(trial),add_special_tokens=False).ids)<=256:
            picked=trial;seen.add(key);used.setdefault(f,set()).update(ids)
    return render(picked)
