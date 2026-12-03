"""Frozen OCR evaluation. Primary split excludes every video used for OCR development."""
import argparse
import fcntl
import importlib
import json
from pathlib import Path
import sqlite3
import sys

import cv2
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'block_qa'))
import evaluate
from evaluate import bc, e

DEV = ROOT/'block_qa/results/ed2cae4341ae2c30'
def readonly(path):
    return sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)

def load():
    manifest = bc.read(DEV/'manifest.json')
    sources = [Path(evaluate.__file__), ROOT/'block_qa/prepare.py', Path(e.__file__), Path(bc.__file__),
               e.BASE/'plan.json', bc.MODEL/'tokenizer.json', ROOT/'cpu_block_audit/audit.py', ROOT/'screen_text.py']
    assert {p.name:bc.sha(p) for p in sources} == manifest['sources']
    models = {p.name:bc.sha(p) for p in e.MODELS.glob('*.onnx')}
    assert models == bc.read(ROOT/'results/a892dad98c2b24d8/input_summary.json')['models']
    rows = bc.read(e.BASE/'plan.json')['rows']
    src = readonly(e.SOURCE)
    audits = {i:json.loads(s) for i,s in src.execute('select * from audit')}
    refs = {i:json.loads(s) for i,s in src.execute("select id,data from qa where arm='B'")}
    src.close()
    inputs = bc.read(DEV/'inputs.json')
    dev = {r['id']:r for r in bc.read(DEV/'predictions.json')}
    assert bc.signature(inputs) == manifest['inputs']
    assert len(inputs)==len(dev)==39 and len(rows)==len(audits)==len(refs)==714
    assert set(inputs)=={r['index'] for r in rows if r['task_type']=='OCR Problems'}
    videos = {v:bc.read(e.BASE/'video_records'/f'{v}.json')['video'] for v in {r['video_id'] for r in rows}}
    dev_videos = {r['video'] for r in dev.values()}
    for row in rows:
        i=row['index']
        a=audits[i]
        ref=refs[i]
        vid=row['video_id']
        assert vid==a['video'] and ref['id']==a['id']
        stat=(e.V/'datasets/VideoMME/video'/(vid+'.mp4')).stat()
        assert row['video_identity']==dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        subtitle=videos[vid]['evidence'][bc.old.PRIMARY]['continuous']['text']
        original=bc.subtitle_prompt(row,subtitle)
        assert bc.signature(subtitle)==a['b_hash'] and bc.signature(original)==ref['prompt_hash']
        if i in inputs:
            inp=inputs[i]
            result=dev[a['id']]
            assert (inp['id'],inp['video'],inp['frames'])==(a['id'],vid,a['frames'])
            assert (result['video'],result['gt'],result['baseline'])==(vid,a['gt'],ref['pred'])
            assert bc.signature(e.add_screen_text(original,inp['text']))==result['prompt_hash']
    assert sum(refs[i]['pred']==a['gt'] for i,a in audits.items())==536
    holdout=[r['index'] for r in rows if r['video_id'] not in dev_videos]
    freeze=dict(rule='All 714; primary = all questions in videos outside OCR development',
                heldout=holdout,development_videos=sorted(dev_videos),code=bc.sha(__file__),
                source=manifest,models=models,baselines=bc.signature(refs),audits=bc.signature(audits),
                dev_predictions=bc.signature(dev))
    out=HERE/'results'/bc.signature(freeze)[:16]
    out.mkdir(exist_ok=True,parents=True)
    print(f'{out} | held out: {len(holdout)} questions, {len(videos)-len(dev_videos)} videos; total: {len(rows)}',flush=True)
    return rows,audits,refs,inputs,dev,videos,freeze,out

def cpu(rows,audits,dev_inputs,videos,db,limit):
    from prepare import select
    from audit import crop_read, RapidOCR
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(bc.MODEL/'tokenizer.json'))
    cv2.setNumThreads(1)
    old=readonly(ROOT/'results/frames-5819c8256d00c154.sqlite')
    done={i for i, in db.execute('select id from inputs')}
    engine=None
    new=0
    with tqdm(total=len(rows),initial=len(done),desc='CPU OCR',unit='q') as bar:
        for row in rows:
            i=row['index']
            if i in done:
                continue
            if i in dev_inputs:
                inp=dev_inputs[i]
            else:
                if limit is not None and new>=limit:
                    continue
                a=audits[i]
                vid=a['video']
                if engine is None:
                    engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
                    crop_engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
                cap=cv2.VideoCapture(str(e.V/'datasets/VideoMME/video'/(vid+'.mp4')))
                obs={}
                try:
                    fps=cap.get(cv2.CAP_PROP_FPS)
                    assert cap.isOpened() and abs(fps-videos[vid]['fps'])<.1
                    for f in sorted(set(a['frames'])):
                        key=f'{vid}:{f}'
                        def detect():
                            cached=old.execute('select data from frames where id=?',(key,)).fetchone()
                            return json.loads(cached[0]) if cached else e.observe(engine,cap,f)
                        lines=e.sql_store(db,'frames',key,detect)
                        obs[f]=[lines,crop_read(cap,f,lines,row['question'],crop_engine)]
                finally:
                    cap.release()
                text=select(obs,row['question'],fps,tok)
                inp=dict(id=a['id'],video=vid,frames=a['frames'],text=text,tokens=len(tok.encode(text,add_special_tokens=False).ids))
                new+=1
            assert inp['tokens']<=256
            with db:
                db.execute('insert into inputs values(?,?)',(i,json.dumps(inp,ensure_ascii=False)))
            bar.update()

def infer(model,proc,codec,row,v,a,prompt):
    import torch
    video=e.V/'datasets/VideoMME/video'/(a['video']+'.mp4')
    x=evaluate.processor_input(proc,codec,row,v,a,video,prompt)
    gpu={k:t.to(model.device,dtype=model.dtype) if k=='pixel_values' else t.to(model.device) for k,t in x.items()}
    with torch.inference_mode():
        y=model.generate(**gpu,max_new_tokens=32,do_sample=False)
    raw=proc.tokenizer.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True).strip()
    return raw,bc.parse_answer(raw)

def qa(rows,audits,refs,dev,videos,db):
    inputs={i:json.loads(s) for i,s in db.execute('select * from inputs')}
    assert set(inputs)==set(audits)
    done={i for i, in db.execute('select id from qa')}
    model=None
    with tqdm(total=len(rows),initial=len(done),desc='Frozen paired QA',unit='q') as bar:
        for row in rows:
            i=row['index']
            if i in done:
                continue
            a=audits[i]
            v=videos[a['video']]
            inp=inputs[i]
            ref=refs[i]
            assert (inp['id'],inp['video'],inp['frames'])==(a['id'],a['video'],a['frames'])
            original=bc.subtitle_prompt(row,v['evidence'][bc.old.PRIMARY]['continuous']['text'])
            prompt=e.add_screen_text(original,inp['text'])
            digest=bc.signature(prompt)
            reuse=dev.get(a['id'])
            if reuse is None and prompt==original:
                reuse=ref
            if reuse is not None:
                assert reuse['prompt_hash']==digest
                raw,pred=reuse['raw'],reuse['pred']
                origin='development' if a['id'] in dev else 'identical_baseline'
            else:
                if model is None:
                    import torch, transformers
                    proc=transformers.AutoProcessor.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True)
                    proc.image_processor.max_pixels=150000
                    proc.image_processor.min_pixels=3136
                    model=transformers.AutoModelForCausalLM.from_pretrained(str(bc.MODEL),trust_remote_code=True,
                            local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0}).eval()
                    codec=importlib.import_module('.codec_video_processing_mage_vl',type(proc).__module__.rsplit('.',1)[0])
                raw,pred=infer(model,proc,codec,row,v,a,prompt)
                origin='generated'
            result=dict(id=a['id'],video=a['video'],duration=row['duration'],task=row['task_type'],gt=a['gt'],
                        baseline=ref['pred'],pred=pred,raw=raw,tokens=inp['tokens'],origin=origin,prompt_hash=digest)
            with db:
                db.execute('insert into qa values(?,?)',(i,json.dumps(result,ensure_ascii=False)))
            bar.update()

def metrics(rows):
    n=len(rows)
    base=sum(r['gt']==r['baseline'] for r in rows)
    return dict(n=n,videos=len({r['video'] for r in rows}),baseline_correct=base,baseline_accuracy=base/n,
                accuracy=sum(r['gt']==r['pred'] for r in rows)/n,unparsed=sum(r['pred'] not in ('A','B','C','D') for r in rows),
                **evaluate.paired(rows,'baseline'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','pilot','cpu','qa'])
    stage=parser.parse_args().stage
    rows,audits,refs,inputs,dev,videos,freeze,out=load()
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bc.atom(out/'protocol.json',freeze)
    db=sqlite3.connect(out/'checkpoint.sqlite')
    for table in ('inputs','qa','frames'):
        db.execute(f'create table if not exists {table}(id text primary key,data text not null)')
    if stage in ('cpu','pilot'):
        cpu(rows,audits,inputs,videos,db,1 if stage=='pilot' else None)
    if stage=='qa':
        qa(rows,audits,refs,dev,videos,db)
        results={i:json.loads(s) for i,s in db.execute('select * from qa')}
        assert set(results)==set(audits)
        scores=dict(heldout_videos=metrics([results[i] for i in freeze['heldout']]),overall=metrics(list(results.values())),
                    development_questions=metrics([results[i] for i in inputs]))
        bc.atom(out/'predictions.json',[results[r['index']] for r in rows])
        bc.atom(out/'summary.json',scores)
        print(scores,flush=True)

if __name__=='__main__':
    main()
