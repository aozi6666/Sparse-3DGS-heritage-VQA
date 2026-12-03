"""Cached, auditable evidence selection for frozen AKS+Codec and SRT inputs."""
import argparse
import fcntl
import json
import sqlite3
import sys
from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'full_qa'))
import full
from full import bc, e
from blocks import select

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['cpu','qa-retrospective'])
    args=parser.parse_args()
    rows,audits,refs,_,_,videos,prior,source=full.load()
    old=full.readonly(source/'checkpoint.sqlite')
    fallback=full.readonly(ROOT/'results/frames-5819c8256d00c154.sqlite')
    preds={r['id']:r for r in bc.read(source/'predictions.json')}
    assert len(preds)==714
    manifest=dict(population='714 previously evaluated questions; retrospective only',prior=bc.signature(prior),
                  files={p.name:bc.sha(p) for p in (Path(__file__),HERE/'blocks.py',Path(full.__file__),
                          source/'predictions.json',source/'checkpoint.sqlite',ROOT/'results/frames-5819c8256d00c154.sqlite')},
                  source_boxes='original resolution full-frame detections, original pixel coordinates, zero-based slot')
    out=HERE/'results'/bc.signature(manifest)[:16]
    out.mkdir(exist_ok=True,parents=True)
    print('Output:',out,flush=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bc.atom(out/'protocol.json',manifest)
    db=sqlite3.connect(out/'checkpoint.sqlite')
    for table in ('inputs','qa'):
        db.execute(f'create table if not exists {table}(id text primary key,data text not null)')
    tok=Tokenizer.from_file(str(bc.MODEL/'tokenizer.json'))
    done={i for i, in db.execute('select id from inputs')}
    with tqdm(total=len(rows),initial=len(done),desc='CPU grounded OCR') as bar:
        for row in rows:
            i=row['index']
            if i in done:continue
            a=audits[i]
            vid=a['video']
            frames={}
            for slot,f in zip(a['slots'],a['frames']):
                key=(f'{vid}:{f}',)
                hit=old.execute('select data from frames where id=?',key).fetchone() or fallback.execute('select data from frames where id=?',key).fetchone()
                if hit is None: raise ValueError(f'Missing cached source frame {key}')
                frames[f]=(slot,json.loads(hit[0]))
            v=videos[vid]
            text,blocks=select(row['question'],frames,v['fps'],v['total_frames']/v['fps'],tok)
            count=len(tok.encode(text,add_special_tokens=False).ids)
            assert count<=256 and all(frames[b['frame']][0]==b['slot'] for b in blocks)
            inp=dict(id=a['id'],frames=a['frames'],video=vid,text=text,tokens=count,blocks=blocks)
            with db: db.execute('insert into inputs values(?,?)',(i,json.dumps(inp,ensure_ascii=False)))
            bar.update()
    prepared={i:json.loads(s) for i,s in db.execute('select * from inputs')}
    assert len(prepared)==len(rows)
    cases={'132-2','447-3','402-1','180-3','063-1','645-3','846-2','001-1'}
    audit={v['id']:v['text'] for v in prepared.values() if v['id'] in cases}
    bc.atom(out/'acceptance.json',audit)
    reusable={}
    for row in rows:
        i=row['index']
        a=audits[i]
        v=videos[a['video']]
        base=bc.subtitle_prompt(row,v['evidence'][bc.old.PRIMARY]['continuous']['text'])
        oldpred=preds[a['id']]
        assert oldpred['gt']==a['gt'] and oldpred['baseline']==refs[i]['pred']
        if prepared[i]['text'] and bc.signature(e.add_screen_text(base,prepared[i]['text']))==oldpred['prompt_hash']:
            reusable[a['id']]=oldpred
    print('Questions with selected blocks:',sum(bool(r['text']) for r in prepared.values()),'identical OCR prompts:',len(reusable))
    if args.stage=='qa-retrospective':
        full.qa(rows,audits,refs,reusable,videos,db)
        paired=[]
        for i,s in db.execute('select * from qa order by id'):
            rec=json.loads(s)
            rec['original_ocr']=preds[rec['id']]['pred']
            paired.append(rec)
        assert len(paired)==len(rows)
        def metric(name):
            return dict(reference_correct=sum(r[name]==r['gt'] for r in paired),**full.evaluate.paired(paired,name))
        bc.atom(out/'predictions.json',paired)
        summary={s:metric(s) for s in ['baseline','original_ocr']}
        bc.atom(out/'summary.json',summary)
        print(summary)

if __name__=='__main__':main()
