"""CPU-only incremental OCR audit of source patches from displaced codec canvases."""
import argparse
import collections
import fcntl
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from tokenizers import Tokenizer
from tqdm import tqdm

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'full_qa'),str(ROOT/'grounded_blocks')]
import full
from full import bc,e
from blocks import candidates, normal

def islands(points):
    pending=set(points)
    while pending:
        todo=[pending.pop()]
        component=[]
        while todo:
            y,x=todo.pop()
            component.append((y,x))
            for nb in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if nb in pending:
                    pending.remove(nb)
                    todo.append(nb)
        yield component

def propose(pos,a,meta):
    rh,rw=meta['resize_hw']
    patch=meta['patch']
    groups=collections.defaultdict(dict)
    excluded=set(a['frames'])
    for slot in a['slots']:
        for frame,y,x in pos[slot].tolist():
            if frame>=0 and frame not in excluded and 0<=y*patch<rh and 0<=x*patch<rw:
                groups[frame].setdefault((y,x),set()).add(slot)
    best=[]
    for frame,cells in groups.items():
        group=max(islands(sorted(cells)),key=lambda g:(len(g),-min(g)[0],-min(g)[1]))
        if len(group)>=2:
            best.append((frame,sorted(group),sorted(set.union(*(cells[c] for c in group)))))
    # One largest connected region per frame, spread eight reads over eligible times.
    best.sort()
    for bucket in np.array_split(np.arange(len(best)),min(8,len(best)) or 1):
        if len(bucket):
            yield max((best[i] for i in bucket),key=lambda entry:len(entry[1]))

def read_region(cap,frame,cells,meta,engine):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,img=cap.read()
    if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-frame-1)>1:raise ValueError(f'Bad seek {frame}')
    h,w=img.shape[:2]
    rh,rw=meta['resize_hw']
    p=meta['patch']
    sx=w/rw*p
    sy=h/rh*p
    ys,xs=zip(*cells)
    x=max(0,math.floor((min(xs)-1)*sx));y=max(0,math.floor((min(ys)-1)*sy))
    r=min(w,math.ceil((max(xs)+2)*sx));b=min(h,math.ceil((max(ys)+2)*sy))
    lines,_=engine(img[y:b,x:r],use_cls=False)
    kept=[]
    for box,text,score in lines or []:
        pts=[[float(u)+x,float(v)+y] for u,v in box]
        left,top=np.min(pts,axis=0);right,bottom=np.max(pts,axis=0)
        if any(cx*sx<right and (cx+1)*sx>left and cy*sy<bottom and (cy+1)*sy>top for cy,cx in cells):
            kept.append(dict(text=text,box=pts,score=float(score)))
    return dict(crop=[x,y,r,b],lines=kept)

def pack(base,pool,tok):
    def count(s):return len(tok.encode(s,add_special_tokens=False).ids)
    result={}
    for limit in (256,512,1024):
        text=base
        ids=[]
        for i,row in enumerate(pool):
            line=f"[{row['time']:.1f}s, source frame {row['frame']}] {row['text']}"
            trial=(text+'\n'+line).strip()
            if count(trial)<=limit:
                text=trial
                ids.append(i)
        result[limit]=dict(tokens=count(text),added=ids)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    rows,audits,_,_,_,videos,_,prior=full.load()
    src=ROOT/'grounded_blocks/results/4a1eb206538eb19d/checkpoint.sqlite'
    grounded=full.readonly(src)
    signature=bc.signature([bc.sha(__file__),bc.sha(src),prior.name,bc.sha(ROOT/'grounded_blocks/blocks.py')])[:16]
    out=HERE/'results'/signature
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(out/'audit.sqlite')
    for tab in ('regions','questions'):
        db.execute(f'create table if not exists {tab}(id text primary key,data text not null)')
    tok=Tokenizer.from_file(str(bc.MODEL/'tokenizer.json'))
    engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
    done={i for i, in db.execute('select id from questions')}
    metas={}
    start=time.monotonic()
    with tqdm(total=len(rows),initial=len(done),desc='CPU displaced-patch OCR') as bar:
        for row in rows:
            i=row['index']
            if i in done:continue
            a=audits[i];vid=a['video'];v=videos[vid]
            if vid not in metas:
                directory=Path(str(bc.local(v['cache_dir'])).replace('/VLM/eval_results/','/VLM/evaluation/results/'))
                path=directory/'src_patch_position.npy'
                assert bc.sha(path)==next(d for f,d in v['cache_files_sha256'].items() if Path(f).name==path.name)
                meta=bc.read(directory/'meta.json')
                pos=np.load(path,mmap_mode='r').reshape(len(v['canvas_files']),-1,3)
                assert meta['pad_bottom_right'] is not None and abs(meta['fps']-v['fps'])<.1
                metas[vid]=meta,pos
            meta,pos=metas[vid]
            original=json.loads(grounded.execute('select data from inputs where id=?',(i,)).fetchone()[0])
            assert original['id']==a['id'] and original['frames']==a['frames']
            seen={normal(b['text']) for b in original['blocks']}
            pool=[];trace=[]
            cap=cv2.VideoCapture(str(e.V/'datasets/VideoMME/video'/(vid+'.mp4')))
            try:
                for frame,cells,slots in propose(pos,a,meta):
                    key=bc.signature([vid,frame,cells])
                    rec=e.sql_store(db,'regions',key,lambda:read_region(cap,frame,cells,meta,engine))
                    trace.append(dict(id=key,frame=frame,cells=cells,displaced_slots=slots))
                    for score,block in candidates(row['question'],{frame:(slots[0],rec['lines'])},v['fps'],v['total_frames']/v['fps']):
                        block.pop('slot')
                        pool.append(dict(block,score=score,region=key))
            finally:cap.release()
            unique=[]
            for block in sorted(pool,key=lambda b:(-b['score'],b['frame'])):
                key=normal(block['text'])
                if key and key not in seen:
                    seen.add(key);unique.append(block)
            result=dict(id=a['id'],video=vid,base=original['text'],regions=trace,extra=unique,budgets=pack(original['text'],unique,tok))
            with db:db.execute('insert into questions values(?,?)',(i,json.dumps(result,ensure_ascii=False)))
            bar.update()
            if args.pilot:break
    records=[json.loads(s) for s, in db.execute('select data from questions')]
    summary=dict(n=len(records),regions=db.execute('select count(*) from regions').fetchone()[0],
                 questions_with_added={b:sum(bool(r['budgets'][b]['added']) for r in records) for b in ('256','512','1024')},
                 changed_vs_256={b:sum(r['budgets'][b]['added']!=r['budgets']['256']['added'] for r in records) for b in ('512','1024')})
    bc.atom(out/'summary.json',summary)
    print(out,summary,'elapsed',round(time.monotonic()-start,1))
if __name__=='__main__':main()
