"""No GPU: select the already-generated answer of an exactly matching prompt."""
import hashlib,json,sqlite3,math
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm
from gate import gate,reason
HERE=Path(__file__).resolve().parent
V=HERE.parent
src=V/'videomme_full/results/f0f6e4ea90e511f9'
D=sqlite3.connect((src/'checkpoint.sqlite').as_uri()+'?mode=ro',uri=True)
def read(p):return json.loads(p.read_text())
def digest(data):return hashlib.sha256(data).hexdigest()
def write(p,txt):
    with NamedTemporaryFile('w',dir=p.parent,delete=False) as f:
        f.write(txt);tmp=Path(f.name)
    tmp.replace(p)
labels={x['question_id']:x for x in read(V/'vendor/AKS/datasets/videomme/videomme.json')}
arms=('fixed20','fixed20_ocr','fixed20_srt','fixed20_srt_ocr')
data={a:{i:json.loads(v) for i,v in D.execute('select id,data from qa where arm=?',(a,))} for a in arms}
assert all(set(d)==set(labels) and len(d)==2700 for d in data.values())
# A single decision per question, shared between the two SRT conditions.
records=[]
for i,q in tqdm(sorted(labels.items()),desc='Exact paired replay'):
    b,o,s,g=[data[a][i] for a in arms]
    blocks=g['blocks']
    assert all((r['slots'],r['frames'],r['video'],r['answer'])==(b['slots'],b['frames'],q['videoID'],q['answer']) for r in (b,o,s,g))
    assert all(b['frames'][b['slots'].index(x['slot'])]==x['frame'] for x in blocks)
    assert o['ocr_tokens']==g['ocr_tokens'] and o['subtitle_tokens']==0
    if not blocks:
        assert b['prompt_hash']==o['prompt_hash'] and s['prompt_hash']==g['prompt_hash']
        assert b['pred']==o['pred'] and s['pred']==g['pred']
    keep,why=gate(q['question'],blocks)
    prior=reason(q['question'],blocks)=='keep'
    row=dict(id=i,video=b['video'],split=b['split'],duration=b['duration'],task=b['task'],answer=b['answer'],keep=keep,reason=why,prior=prior)
    for arm,x,y in [('no_srt',b,o),('srt',s,g)]:
        row[arm]=dict(base=x['pred'],ocr=y['pred'],prior=(y if prior else x)['pred'],gate=(y if keep else x)['pred'],prompt=(y if keep else x)['prompt_hash'])
    records.append(row)
def summarize(rows,arm):
    def correct(k):return sum(r[arm][k]==r['answer'] for r in rows)
    pairs=Counter((r[arm]['base']==r['answer'],r[arm]['ocr']==r['answer'],r['keep']) for r in rows)
    return dict(n=len(rows),kept=sum(r['keep'] for r in rows),correct={k:correct(k) for k in ('base','ocr','prior','gate')},
                kept_gain=pairs[False,True,True],kept_loss=pairs[True,False,True],removed_gain=pairs[False,True,False],removed_loss=pairs[True,False,False])
# Report removal of the explicitly named design examples by VIDEO, not by question.
named={labels[i]['videoID'] for i in ('346-2','035-2','447-3')}
groups={'all':records,'old714':[r for r in records if r['split']=='old714'],'new1986':[r for r in records if r['split']=='new1986'],
        'except_three_named_videos':[r for r in records if r['video'] not in named]}
report={a:{k:summarize(rs,a) for k,rs in groups.items()} for a in ('no_srt','srt')}
report['by_reason']={why:summarize([r for r in records if r['reason']==why],'no_srt') for why in sorted({r['reason'] for r in records})}
code_hash=digest((HERE/'gate.py').read_bytes()+(V/'ocr_sufficiency_replay/rule.py').read_bytes())
lines=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records)
out=HERE/'results'/digest(code_hash.encode()+(HERE/'replay.py').read_bytes()+lines.encode())[:16]
out.mkdir(parents=True,exist_ok=True)
report['gate_sha256']=code_hash
write(out/'paired.jsonl',lines);write(out/'summary.json',json.dumps(report,indent=2))
print(out,json.dumps(report,indent=2))
