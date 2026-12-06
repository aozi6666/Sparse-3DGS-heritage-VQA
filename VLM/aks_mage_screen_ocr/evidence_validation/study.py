"""CPU evaluation. Raters receive only the reviewer directory; keys stay with the coordinator."""
import argparse
import collections
import hashlib
import html
import json
import random
import re
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import cv2
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VLM = ROOT.parent
OUT = HERE/'results'
VIDEO = VLM/'datasets/VideoMME/video'
SEED = 45533

def read_inputs(run):
    path = ROOT/run/'checkpoint.sqlite'
    with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True) as db:
        return {r['id']:r for (data,) in db.execute('select data from inputs') for r in [json.loads(data)]}

def sample():
    new = read_inputs('grounded_blocks/results/4a1eb206538eb19d')
    old = read_inputs('full_qa/results/2ad5ff465310334a')
    qs = {q['question_id']:q for q in json.loads((VLM/'vendor/AKS/datasets/videomme/videomme.json').read_text())}
    ids = sorted(i for i in new if new[i]['text'])
    assert len(ids)==171 and new.keys()==old.keys()
    rng = random.Random(SEED)
    rng.shuffle(ids)
    # One question per video, up to ten per duration. No predictions or labels used.
    used=set()
    counts=collections.Counter()
    records=[]
    for i in ids:
        q=qs[i]; v=new[i]['video']; d=q['duration']
        if v in used or counts[d]>=10:continue
        assert old[i]['video']==v==q['videoID'] and old[i]['frames']==new[i]['frames']
        used.add(v); counts[d]+=1
        records.append((i,q,new[i],old[i]))
    assert len(records)==30
    return records

def read_frame(cap,f):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f)
    ok,img=cap.read()
    if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-f-1)>1:raise ValueError(f'Decode failed at {f}')
    return img

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)

def prepare(records):
    public=OUT/'reviewer'
    public.mkdir(exist_ok=True,parents=True)
    frames_dir=public/'frames'; frames_dir.mkdir(exist_ok=True)
    rng=random.Random(SEED+1)
    sides=[0,1]*(len(records)//2);rng.shuffle(sides)
    key={}; pages=[]
    for j,((qid,q,new,old),side) in enumerate(tqdm(zip(records,sides),total=len(records),desc='Blind packet')):
        code=f'Q{j+1:02d}'
        key[code]=dict(id=qid,new_side='AB'[side],duration=q['duration'])
        cap=cv2.VideoCapture(str(VIDEO/(new['video']+'.mp4')))
        gallery=[]
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            for k,f in enumerate(sorted(set(new['frames']))):
                rel=f'frames/{code}_{k}.jpg'
                path=public/rel
                if not path.exists():
                    img=read_frame(cap,f)
                    # Full source resolution for checking small characters.
                    tmp=path.with_suffix('.tmp.jpg')
                    if not cv2.imwrite(str(tmp),img,[cv2.IMWRITE_JPEG_QUALITY,88]):raise IOError(path)
                    tmp.replace(path)
                gallery.append(f'<a href="{rel}" target="_blank"><img loading="lazy" src="{rel}" width="138"><br>{f/fps:.1f}s</a>')
        finally:cap.release()
        texts=[old['text'],old['text']];texts[side]=new['text']
        sections=[]
        for label,text in zip('AB',texts):
            # Equalize presentation. Tests selection/localization through time, not canvas-tag utility.
            text=re.sub(r', canvas \d+\]',']',text)
            sections.append(f'<h4>{label}</h4><pre>{html.escape(text or "（空）")}</pre>')
        pages.append(f'<article><h2>{code}</h2><p>{html.escape(q["question"])}</p><pre>{html.escape(chr(10).join(q["options"]))}</pre>'+''.join(sections)+'<details><summary>核验同一组原帧（点图放大）</summary><div>'+''.join(gallery)+'</div></details></article>')
    (public/'评阅.html').write_text('<meta charset=utf-8><title>画面文字证据盲评</title><style>body{max-width:900px;margin:auto;font:17px sans-serif}article{border-top:1px solid;padding:10px}pre{white-space:pre-wrap}div{display:flex;flex-wrap:wrap;gap:8px}</style><h1>画面文字证据盲评</h1><p>先读题及两份证据，再打开原帧核验。独立填写同目录评分表。不要查答案或与另一位评阅者讨论。</p>'+''.join(pages))
    header='case\tlocation_A\tlocation_B\tsupport_A\tsupport_B\tobservation\n'
    ratings=public/'ratings.tsv'
    if not ratings.exists():ratings.write_text(header+''.join(c+'\t\t\t\t\t\n' for c in key))
    (public/'说明.txt').write_text('A/B 顺序逐题随机。每位评阅者独立复制 ratings.tsv 并用不同文件名保存。定位：0 无相关时刻，1 仅定位主题或存在歧义，2 能从时间和原帧核实与题意相关的文字或事件。区分选项：0 无可用信息，1 可排除或缩小部分选项，2 可用证据和该帧区分一个选项。observation 写时间和可见依据，若没有则写“无”。评分不参照标准答案。')
    save(OUT/'private_key.json',key)

def score(paths):
    import csv
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit('缺少已填写的评分表：' + '、'.join(missing) +
                         '。请使用两位评阅者独立完成的 TSV 文件路径。空白模板在 results/reviewer/ratings.tsv。')
    key=json.loads((OUT/'private_key.json').read_text())
    if len({p.resolve() for p in paths})!=len(paths):raise ValueError('Duplicate rater file')
    all_scores=[]
    for p in paths:
        with p.open(encoding='utf-8-sig') as fp:rows=list(csv.DictReader(fp,delimiter='\t'))
        assert len(rows)==len(key) and {r['case'] for r in rows}==key.keys()
        one={}
        for r in rows:
            if not r['observation'].strip():raise ValueError(f'{p} {r["case"]}: missing observation')
            new=key[r['case']]['new_side']
            old='B' if new=='A' else 'A'
            one[r['case']]={}
            for k in ['location','support']:
                a,b=(int(r[k+'_'+s]) for s in (new,old))
                assert a in range(3) and b in range(3)
                one[r['case']][k]=(a,b)
        all_scores.append(one)
    summary={}
    for k in ['location','support']:
        diffs=[statistics.mean(one[c][k][0]-one[c][k][1] for one in all_scores) for c in key]
        summary[k]=dict(n=len(diffs),mean_paired_difference=statistics.mean(diffs),
                        wins=sum(d>0 for d in diffs),ties=diffs.count(0),losses=sum(d<0 for d in diffs))
        if len(all_scores)>1:
            summary[k]['all_raters_exact_agreement']=sum(len({one[c][k][s] for one in all_scores})==1 for c in key for s in [0,1])/(2*len(key))
    save(OUT/'human_summary.json',dict(raters=len(paths),results=summary));print(summary)

def memory(records):
    sys.path.insert(0,str(ROOT/'runtime'))
    sys.path.insert(0,str(ROOT))
    from rapidocr_onnxruntime import RapidOCR
    import experiment as e
    engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    schedule=[]
    # Two downstream reads of the same region-bearing source frame per question.
    for _,_,new,_ in records:
        b=new['blocks'][0]; schedule.append((new['video'],b['frame']))
    from tempfile import TemporaryDirectory
    stats={}; hashes={}
    with TemporaryDirectory(dir=OUT) as tmp:
        for reuse in (False,True):
            reads=hits=0; fingerprints=[]
            start=time.monotonic()
            with sqlite3.connect(Path(tmp)/'cache.sqlite') as db:
                db.execute('create table if not exists frames (id text primary key,data text)')
                for video,f in tqdm(schedule*2,desc='SQLite reuse' if reuse else 'Recompute'):
                    ident=f'{video}:{f}'
                    row=db.execute('select data from frames where id=?',(ident,)).fetchone() if reuse else None
                    if row:
                        raw=row[0];hits+=1
                    else:
                        cap=cv2.VideoCapture(str(VIDEO/(video+'.mp4')))
                        try:lines=e.observe(engine,cap,f)
                        finally:cap.release()
                        reads+=1
                        raw=json.dumps(lines,sort_keys=True)
                        if reuse:
                            with db:db.execute('insert into frames values(?,?)',(ident,raw))
                    fingerprints.append(hashlib.sha256(raw.encode()).hexdigest())
            arm='reuse' if reuse else 'fresh'
            hashes[arm]=fingerprints
            stats[arm]=dict(requests=len(fingerprints),decodes=reads,ocr_calls=reads,hits=hits,seconds=time.monotonic()-start)
    stats['same_outputs']=hashes['reuse']==hashes['fresh']
    save(OUT/'memory_summary.json',stats)
    if not stats['same_outputs']:raise ValueError('Outputs differ; inspect before reporting.')
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','memory','score'])
    p.add_argument('files',nargs='*',type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1);OUT.mkdir(exist_ok=True)
    if args.action=='score':
        if not args.files:p.error('Supply completed rater TSV files')
        score(args.files)
    elif args.action=='prepare':prepare(sample())
    else:memory(sample())
