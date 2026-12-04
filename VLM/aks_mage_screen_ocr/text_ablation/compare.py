"""Retrospective paired text-input ablation on the frozen 714 questions."""
import argparse
import fcntl
import json
import sqlite3
import sys
from pathlib import Path
from tqdm import tqdm

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'full_qa'))
from full import e,bc,readonly
from transformers import AutoProcessor

def paired(rows,first,second):
    gains=sum(r[first]!=r['gt']==r[second] for r in rows)
    losses=sum(r[first]==r['gt']!=r[second] for r in rows)
    return dict(n=len(rows),gains=gains,losses=losses,delta_pp=100*(gains-losses)/len(rows))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    check=ap.parse_args().check
    frozen=ROOT/'grounded_blocks/results/4a1eb206538eb19d'
    db=readonly(frozen/'checkpoint.sqlite')
    inputs={i:json.loads(s) for i,s in db.execute('select * from inputs')}
    pred={r['id']:r for r in bc.read(frozen/'predictions.json')}
    source=readonly(e.SOURCE)
    audits={i:json.loads(s) for i,s in source.execute('select * from audit')}
    refs={i:json.loads(s) for i,s in source.execute("select id,data from qa where arm='B'")}
    plan=bc.read(e.BASE/'plan.json')['rows']
    assert len(plan)==len(inputs)==len(pred)==714
    proc=AutoProcessor.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True)
    jobs={}
    records=[]
    arms=['question','subtitle','ocr','subtitle_ocr']
    for row in tqdm(plan,desc='Check paired prompts'):
        i=row['index']
        inp=inputs[i]; a=audits[i]; r=pred[a['id']]
        assert inp['id']==r['id'] and inp['frames']==a['frames'] and r['gt']==a['gt']
        v=bc.read(e.BASE/'video_records'/f"{r['video']}.json")['video']
        sub=v['evidence'][bc.old.PRIMARY]['continuous']['text']
        original=bc.subtitle_prompt(row,sub)
        assert bc.signature(original)==refs[i]['prompt_hash']
        screen=inp['text']
        assert bc.signature(e.add_screen_text(original,screen))==r['prompt_hash']
        rec=dict(id=r['id'],gt=r['gt'],selected=bool(screen),visual=a['K20'],visual_srt=r['baseline'],
                 matched_old=r['original_ocr'] if screen else r['baseline'],visual_srt_ocr=r['pred'])
        for arm,s,o in zip(arms,['',sub,'',sub],['','',screen,screen]):
            prompt=e.add_screen_text(bc.subtitle_prompt(row,s),o)
            chat=proc.apply_chat_template([dict(role='user',content=[dict(type='text',text=prompt)])],
                                          tokenize=False,add_generation_prompt=True)
            key=bc.signature(chat)
            if key not in jobs:
                batch=proc.tokenizer(chat,return_tensors='pt')
                assert not any((batch.input_ids==proc.tokenizer.convert_tokens_to_ids(t)).any() for t in ['<|image_pad|>','<|video_pad|>'])
                jobs[key]=chat
            rec[arm]=key
        records.append(rec)
    selected=[r for r in records if r['selected']]
    assert len(selected)==171 and sum(r['visual']==r['gt'] for r in records)==485
    token=bc.signature([bc.sha(__file__),records,bc.sha(bc.MODEL/'config.json'),bc.sha(bc.MODEL/'tokenizer.json')])[:16]
    out=HERE/'results'/token
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    matched=dict(correct=sum(r['matched_old']==r['gt'] for r in records),
                 selected=paired(selected,'matched_old','visual_srt_ocr'),overall=paired(records,'matched_old','visual_srt_ocr'))
    bc.atom(out/'matched_ocr.json',matched)
    print(out,'unique text generations:',len(jobs),'matched:',matched,flush=True)
    if check:return
    import torch
    from transformers import AutoModelForCausalLM
    db=sqlite3.connect(out/'checkpoint.sqlite')
    db.execute('create table if not exists qa(hash text primary key, raw text, pred text)')
    saved={k:p for k,p in db.execute('select hash,pred from qa')}
    model=None
    with tqdm(total=len(jobs),initial=len(saved),desc='Text-only QA') as bar:
        for key,chat in jobs.items():
            if key in saved:continue
            if model is None:
                model=AutoModelForCausalLM.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True,
                    torch_dtype=torch.bfloat16,device_map={'':0}).eval()
            x=proc.tokenizer(chat,return_tensors='pt').to(model.device)
            with torch.inference_mode():
                y=model.generate(**x,max_new_tokens=32,do_sample=False)
            raw=proc.tokenizer.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip()
            answer=bc.parse_answer(raw)
            with db:db.execute('insert into qa values(?,?,?)',(key,raw,answer))
            saved[key]=answer
            bar.update()
    for r in records:
        for arm in arms:r[arm]=saved[r[arm]]
    metrics={k:dict(correct=sum(r[k]==r['gt'] for r in records),n=len(records),unparsed=sum(r[k] not in ('A','B','C','D') for r in records)) for k in arms+['visual','visual_srt','visual_srt_ocr','matched_old']}
    contrasts={f'{a}_to_{b}':paired(records,a,b) for a,b in [('question','subtitle'),('subtitle','subtitle_ocr'),('visual','visual_srt'),('visual_srt','visual_srt_ocr'),('subtitle_ocr','visual_srt_ocr'),('subtitle','visual_srt')]}
    bc.atom(out/'predictions.json',records)
    bc.atom(out/'summary.json',dict(metrics=metrics,paired=contrasts))
    print(metrics)
if __name__=='__main__':main()
