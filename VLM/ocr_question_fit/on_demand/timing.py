"""Live no-SRT routing, reusing a single Codec pass and per-video raw OCR cache."""
import argparse,fcntl,json,platform,sqlite3,sys,tempfile
from pathlib import Path
from unittest.mock import patch
from collections import Counter,defaultdict
from contextlib import closing
from time import perf_counter
from common import V,HERE,SOURCE,FROZEN,read,refs,sha,atomic
from policy import adopt
sys.path.insert(0,str(V/'videomme_full'))
import protocol as p
import engine as engine_module
from engine import Engine,Video,render,add_screen_text
import torch
from tqdm import tqdm

def questions(sample,meta):
    labels,frames,scores,picks=map(read,(p.LABELS,p.FRAMES,p.SCORES,p.PICKS))
    groups=defaultdict(list)
    for label,ids,values,sel in zip(labels,frames,scores,picks,strict=True):
        vid=label['videoID']
        if vid not in sample:continue
        lookup=dict(zip(map(int,ids),map(float,values),strict=True))
        ranked=[[] for _ in range(4)]
        for f in sorted(set(map(int,sel))):
            ranked[4*f//meta[vid]['count']].append([f,lookup[f]])
        for quarter in ranked:quarter.sort(key=lambda x:-x[1])
        groups[vid].append(dict(id=label['question_id'],question=label['question'],bodies=[x[2:] for x in label['options']],ranked=ranked))
    assert set(groups)==set(sample) and all(len(rs)==3 for rs in groups.values())
    return groups

def one_video(engine,vid,meta,rows,tmp,check):
    # Cold frame observations for this video; its three questions share OCR reads.
    with closing(sqlite3.connect(':memory:')) as cache:
        cache.execute('create table frames(video text,frame integer,data text,primary key(video,frame))')
        v=Video(engine,vid,meta,tmp,cache)
        try:
            return measure(engine,v,rows,check)
        finally:v.close()

def measure(engine,v,rows,check):
    start=perf_counter();native=v.source(0);codec_s=perf_counter()-start;records=[]
    for q in rows:
        stages={}
        def timed(key,fn):
            t=perf_counter();out=fn();stages[key]=perf_counter()-t
            return out
        t=perf_counter()
        layout=timed('layout',lambda:p.layouts(native,q,20))
        payload=timed('render',lambda:render(native,v.reader(),layout)) if layout else native
        plain=p.subtitle_prompt(q,'')
        def visual(prompt):return engine.answer(v.path,payload,v.cfg,prompt,0)
        base=timed('visual_base',lambda:visual(plain))
        read_s=0.;read_calls=0;observe=engine_module.observe
        def measured_observe(*args):
            nonlocal read_s,read_calls
            begin=perf_counter();result=observe(*args)
            read_s+=perf_counter()-begin;read_calls+=1
            return result
        with patch.object(engine_module,'observe',measured_observe):
            text,blocks=timed('read_and_select_ocr',lambda:v.evidence(q,layout))
        assert len(engine.proc.tokenizer.encode(text,add_special_tokens=False))<=256
        full=add_screen_text(plain,text)
        results={'fixed20':base}
        def call(name,fn):
            result=timed(name,fn);results[name]=result
            return result.get('pred')
        if check:
            call('fixed20_ocr',lambda:visual(full))
            call('ocr_only',lambda:engine.text_answer(full))
            call('question_only',lambda:engine.text_answer(plain))
            ans=reason=None
        else:
            ans,reason=adopt(base['pred'],bool(text),lambda:call('fixed20_ocr',lambda:visual(full)),
                lambda:call('ocr_only',lambda:engine.text_answer(full)),lambda:call('question_only',lambda:engine.text_answer(plain)))
        total=perf_counter()-t
        records.append(dict(id=q['id'],slots=list(layout),frames=list(layout.values()),ocr=text,blocks=blocks,
                            stages_s=stages,frame_read_ocr_s=read_s,frame_read_ocr_calls=read_calls,models=results,final=ans,reason=reason,question_s=total))
        if check:break
    return dict(video=v.vid,codec_s=codec_s,questions=records,online_wall_s=perf_counter()-start)

def validate(record,arms):
    for q in record['questions']:
        i=q['id'];ref=arms['fixed20_ocr'][i]
        assert (q['slots'],q['frames'],q['ocr'])==(ref['slots'],ref['frames'],ref['ocr_text']),i
        for a,r in q['models'].items():
            prev=arms[a][i]
            assert (r['visual_tokens'],r['prompt_hash'])==(prev['visual_tokens'],prev['prompt_hash']),(i,a)

def report(out,db,expect,arms):
    recs=[json.loads(s) for s, in db.execute('select data from completed order by video')]
    assert {r['video'] for r in recs}==set(expect)
    rows=[q for r in recs for q in r['questions']];assert len(rows)==3*len(expect)
    totals=Counter()
    for q in rows:totals.update(q['stages_s'])
    frozen={r['id']:r['new'] for r in map(json.loads,FROZEN.read_text().splitlines())}
    n=len(rows);gold=lambda q:arms['fixed20'][q['id']]['answer']
    summary=dict(videos=len(recs),n=n,codec_s=sum(r['codec_s'] for r in recs),stages_s=totals,
        online_wall_s_per_q=sum(r['online_wall_s'] for r in recs)/n,
        frame_read_ocr_s=sum(q['frame_read_ocr_s'] for q in rows),frame_read_ocr_calls=sum(q['frame_read_ocr_calls'] for q in rows),
        shared_visual_path_s_per_q=(sum(r['codec_s'] for r in recs)+totals['layout']+totals['render']+totals['visual_base'])/n,
        extra_text_s_per_q=(totals['ocr_only']+totals['question_only'])/n,
        calls=Counter(a for q in rows for a in q['models']),
        live_correct=sum(q['final']==gold(q) for q in rows),visual_correct=sum(q['models']['fixed20']['pred']==gold(q) for q in rows),
        disagreements_vs_frozen=[q['id'] for q in rows if q['final']!=frozen[q['id']]])
    atomic(out/'summary.json',summary);print(summary,flush=True)

def main(check):
    spec=read(SOURCE/'protocol.json');sample=spec['timing_sample'];meta=spec['videos'];groups=questions(sample,meta);arms=refs()
    short=next(v for v in sample if arms['fixed20'][groups[v][0]['id']]['duration']=='short' and arms['fixed20_ocr'][groups[v][0]['id']]['ocr_text'])
    outroot=HERE/'results';outroot.mkdir(exist_ok=True)
    scratch=HERE/'scratch';scratch.mkdir(exist_ok=True)
    if check:
        engine=Engine(False)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            r=one_video(engine,short,meta[short],groups[short],Path(tmp),True);validate(r,arms)
        print('CPU OK: regenerated nonempty OCR, matched 4 prompt hashes and vision token counts',r['questions'][0]['id'])
        return
    env=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version())
    # Bind checkpoints to frozen inputs, module sources and runtime.
    deps=[HERE/f for f in ('timing.py','policy.py','common.py','run.sh')]
    deps.extend([SOURCE/'protocol.json',FROZEN])
    for rel,expected in spec['source_sha256'].items():
        if sha(V/rel)!=expected:raise RuntimeError(f'Frozen source changed: {rel}')
    for n,pair in spec['weights'].items():
        st=(p.MODEL/n).stat();assert [st.st_size,st.st_mtime_ns]==pair,n
    for vid in sample:
        st=(p.DATA/'video'/f'{vid}.mp4').stat()
        assert (st.st_size,st.st_mtime_ns)==(meta[vid]['bytes'],meta[vid]['mtime_ns']),vid
    manifest=dict(files={f.name:sha(f) for f in deps},sample=list(sample),env=env)
    out=outroot/p.signature(manifest)[:16];out.mkdir(exist_ok=True)
    lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(out/'manifest.json',manifest)
    with closing(sqlite3.connect(out/'timing.sqlite')) as db:
        db.execute('create table if not exists completed(video text primary key,data text)')
        done={v for v, in db.execute('select video from completed')}
        if done!=set(sample):
            engine=Engine(True)
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                # Unmeasured warmup includes all four generation paths.
                one_video(engine,short,meta[short],groups[short],Path(tmp),True)
            for vid in tqdm([v for v in sample if v not in done],total=len(sample),initial=len(done),desc='Online OCR timing',unit='video'):
                with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                    r=one_video(engine,vid,meta[vid],groups[vid],Path(tmp),False)
                validate(r,arms)
                with db:db.execute('insert into completed values(?,?)',(vid,json.dumps(r)))
        report(out,db,sample,arms)
    print(out)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('check','qa'));main(parser.parse_args().mode=='check')
