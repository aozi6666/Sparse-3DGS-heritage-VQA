"""Secondary retrospective experiment: require a change in the text arm plus agreement.
Fixed single policy, independent of the lexical gate; no gold labels in routing.
Text prompts include the original question and choices in both text-only arms.
"""
from collections import Counter
import hashlib,json,sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm

HERE=Path(__file__).resolve().parent
V=HERE.parent
db=sqlite3.connect((V/'videomme_full/results/f0f6e4ea90e511f9/checkpoint.sqlite').as_uri()+'?mode=ro',uri=True)
def decide(v,vo,q,qo):
    return qo in ('A','B','C','D') and q in ('A','B','C','D') and qo!=q and qo==vo
def atomic(path,txt):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(txt);tmp=Path(f.name)
    tmp.replace(path)
arms={a:{i:json.loads(s) for i,s in db.execute('select id,data from qa where arm=?',(a,))}
      for a in ('fixed20','fixed20_ocr','question_only','ocr_only')}
base=arms['fixed20'];assert len(base)==2700 and all(d.keys()==base.keys() for d in arms.values())
rows=[]
for i,v in tqdm(sorted(base.items()),desc='No-SRT independent text contrast'):
    vo,q,qo=(arms[a][i] for a in ('fixed20_ocr','question_only','ocr_only'))
    assert not any(r['subtitle_tokens'] for r in (v,vo,qo,q))
    assert vo['frames']==v['frames'] and vo['slots']==v['slots']
    assert qo['ocr_text']==vo['ocr_text'] and all(r['answer']==v['answer'] for r in (vo,q,qo))
    keep=decide(v['pred'],vo['pred'],q['pred'],qo['pred'])
    rows.append(dict(id=i,video=v['video'],split=v['split'],base=v['pred'],old=vo['pred'],question=q['pred'],text_ocr=qo['pred'],
                     keep=keep,new=vo['pred'] if keep else v['pred'],answer=v['answer']))
named={base[i]['video'] for i in ('346-2','035-2','447-3')}
groups={'all':rows,'old714':[r for r in rows if r['split']=='old714'],'new1986':[r for r in rows if r['split']=='new1986'],
        'except_named':[r for r in rows if r['video'] not in named]}
summary={}
for k,rs in groups.items():
    gains=sum(r['new']==r['answer']!=r['base'] for r in rs);losses=sum(r['base']==r['answer']!=r['new'] for r in rs)
    summary[k]=dict(n=len(rs),accepted=sum(r['keep'] for r in rs),changed=sum(r['new']!=r['base'] for r in rs),
        base=sum(r['base']==r['answer'] for r in rs),old=sum(r['old']==r['answer'] for r in rs),
        new=sum(r['new']==r['answer'] for r in rs),gains=gains,losses=losses)
lines=''.join(json.dumps(r)+'\n' for r in rows)
key=hashlib.sha256(Path(__file__).read_bytes()+lines.encode()).hexdigest()[:16]
out=HERE/'results'/key;out.mkdir(parents=True,exist_ok=True)
atomic(out/'paired.jsonl',lines);atomic(out/'summary.json',json.dumps(summary,indent=2))
print(out,summary)
