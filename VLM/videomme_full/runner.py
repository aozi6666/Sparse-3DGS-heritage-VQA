import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sqlite3
import sys
import tempfile
from time import perf_counter

import cv2
from tqdm import tqdm
import protocol as p
import report

def atom(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

def manifest(groups,metadata,exceptions,selection):
    files=list(p.HERE.glob('*.py'))+[p.HERE/'run.sh',p.PARQUET,p.LABELS,p.FRAMES,p.SCORES,p.PICKS,p.OLD,
        p.V/'aks_mage_budget_final/sampling.py',p.V/'aks_mage_budget_final/render.py',
        p.OCR/'grounded_blocks/blocks.py',p.OCR/'experiment.py',p.OCR/'screen_text.py',p.PRACTICAL/'subtitle_common.py',
        p.PRACTICAL/'practical_common.py',p.PRACTICAL/'continuous_common.py']
    files+=list(p.MODEL.glob('*.py'))+list(p.MODEL.glob('*.json'))+list(p.MODEL.glob('*.jinja'))
    files+=list((p.OCR/'runtime/rapidocr_onnxruntime/models').glob('*.onnx'))
    # Data-file CRC validation is performed at installation. Refuse changed inputs on resume.
    return dict(schema=2,source_sha256={str(f.relative_to(p.V)):p.sha(f) for f in files},
          weights={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in p.MODEL.glob('*.safetensors')},
          videos=metadata,srt_corrections=exceptions,timing_sample=selection,
          splits={v:g[0]['split'] for v,g in groups.items()},arms=p.CORE,short_only='short4',
          decode='greedy 32 tokens; original continuous-subtitle prompt including its empty-text form across all arms',
          control='native K20 slots remain fixed; uniform or global top BLIP candidates assigned by time',
          time='dedicated 36-video stratified paired timing; precomputed BLIP; new cache dir per video/arm; model warmed; disk page cache uncontrolled')

def database(file):
    db=sqlite3.connect(file)
    db.executescript('''pragma synchronous=full;
        create table if not exists frames(video text,frame integer,data text not null,primary key(video,frame));
        create table if not exists qa(id text,arm text,data text not null,primary key(id,arm));
        create table if not exists timing(video text,arm text,data text not null,primary key(video,arm));
        create table if not exists subtitle(video text primary key,data text not null);''')
    return db

@contextmanager
def context(engine,vid,metadata,scratch,db):
    from engine import Video
    if shutil.disk_usage(scratch).free<2*(1<<30):
        raise RuntimeError('Less than 2 GiB free on data disk. Checkpoint saved; resume after freeing space.')
    with tempfile.TemporaryDirectory(dir=scratch,prefix='video-') as path:
        v=Video(engine,vid,metadata[vid],Path(path),db)
        try:yield v
        finally:v.close()

def full(engine,groups,metadata,out,db,scratch):
    done=set(db.execute('select id,arm from qa'))
    total=sum(len(p.arms(q)) for g in groups.values() for q in g)
    assert total==41400
    order=sorted(groups)
    random.Random(20261205).shuffle(order)
    with tqdm(total=total,initial=len(done),desc='Full paired QA',unit='arm-q',mininterval=5) as bar:
        for vid in order:
            todo=[(q,arm) for q in groups[vid] for arm in p.arms(q) if (q['id'],arm) not in done]
            if not todo:continue
            with context(engine,vid,metadata,scratch,db) as video:
                for q,arm in todo:
                    bar.set_postfix_str(f"{q['duration']} {vid} {arm}",refresh=False)
                    prior=None
                    if arm=='fixed20_srt_ocr':
                        prior=json.loads(db.execute('select data from qa where id=? and arm=?',(q['id'],'fixed20_srt')).fetchone()[0])
                    try:r=video.modality(q,arm) if arm in p.OCR_EXTRA else video.evaluate(q,arm,prior)
                    except Exception as err:raise RuntimeError(f"{vid} {q['id']} {arm}") from err
                    with db:
                        if video.sub is not None:
                            db.execute('insert or ignore into subtitle values(?,?)',(vid,json.dumps(video.sub)))
                        db.execute('insert into qa values(?,?,?)',(q['id'],arm,json.dumps(r)))
                    bar.update()
    report.accuracy(db,out,groups)

def paired_timing(engine,groups,metadata,sample,out,db,scratch):
    import torch
    done=set(db.execute('select video,arm from timing'))
    warmed=set()
    with tqdm(total=180,initial=len(done),desc='Isolated paired timing',unit='video-arm',mininterval=4) as bar:
        for vid,order in sample.items():
            for arm in order:
                if (vid,arm) in done:continue
                if arm not in warmed:
                    with context(engine,vid,metadata,scratch,db) as v:v.evaluate(groups[vid][0],arm)
                    warmed.add(arm)
                with context(engine,vid,metadata,scratch,db) as v:
                    torch.cuda.synchronize();start=perf_counter()
                    qs=[v.evaluate(q,arm) for q in groups[vid]]
                    torch.cuda.synchronize();total=perf_counter()-start
                    rec=dict(video=vid,arm=arm,duration=qs[0]['duration'],e2e_s=total,
                             preprocess_s=sum(v.cost.values()),questions=qs)
                with db:db.execute('insert into timing values(?,?,?)',(vid,arm,json.dumps(rec)))
                bar.update()
    report.timing(db,out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',nargs='?',choices=['check','smoke','run'],default='run')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    groups,meta,exceptions=p.load_population()
    sample=p.timing_sample(groups)
    spec=manifest(groups,meta,exceptions,sample)
    out=p.HERE/'results'/p.signature(spec)[:16]
    out.mkdir(exist_ok=True,parents=True)
    atom(out/'protocol.json',spec)
    print('Results:',out,'| 900 videos; 2700 questions; 41400 question-arm records + 180 timing units',flush=True)
    if args.mode=='check':return
    scratch=p.HERE/'scratch'/'active'
    # run.sh holds the exclusive lock. Only this experiment's interrupted video shards are removed.
    if scratch.exists():shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    from engine import Engine
    if args.mode=='smoke':
        e=Engine(False);db=database(':memory:')
        vid=next(iter(groups));q=groups[vid][0]
        with context(e,vid,meta,scratch,db) as video:
            for arm in (*p.arms(q),'rgb64'):
                r=video.modality(q,arm) if arm in p.OCR_EXTRA else video.evaluate(q,arm)
                with db:
                    if video.sub is not None:
                        db.execute('insert or ignore into subtitle values(?,?)',(vid,json.dumps(video.sub)))
                    db.execute('insert into qa values(?,?,?)',(q['id'],arm,json.dumps(r)))
                print('CPU smoke',q['id'],arm,r['visual_tokens'],r['replaced'],r['subtitle_tokens'],r['ocr_tokens'],flush=True)
        return
    db=database(out/'checkpoint.sqlite')
    if db.execute('select count(*) from qa').fetchone()[0]==41400 and db.execute('select count(*) from timing').fetchone()[0]==180:
        report.accuracy(db,out,groups);report.timing(db,out);print('Verified complete:',out);return
    import torch,transformers
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    env=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
             python=platform.python_version(),transformers=transformers.__version__,opencv=cv2.__version__)
    envfile=out/'environment.json'
    if envfile.exists() and p.read(envfile)!=env:raise RuntimeError('Runtime differs from checkpoint: '+str(envfile))
    atom(envfile,env)
    engine=Engine(True)
    full(engine,groups,meta,out,db,scratch)
    paired_timing(engine,groups,meta,sample,out,db,scratch)
    db.close()
    print('Verified complete:',out,flush=True)

if __name__=='__main__':main()
