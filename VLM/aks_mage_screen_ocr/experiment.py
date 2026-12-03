"""Paired B vs B + original-resolution PP-OCR transcript, on the frozen OCR subset."""
import argparse
import collections
import fcntl
import importlib
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

from screen_text import select_text
import cv2
from tqdm import tqdm
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
V = HERE.parent
sys.path.insert(0, str(V/'aks_mage_subtitle_bc'))
import bc

BASE = V/'evaluation/results/practical_mage_v1/24_codec_full714_32768_v1'
SOURCE = V/'aks_mage_subtitle_bc/results/d62405efc78461c4/checkpoint.sqlite'
MODELS = HERE/'runtime/rapidocr_onnxruntime/models'


def sql_store(db, table, key, compute):
    row = db.execute(f'select data from {table} where id=?',(key,)).fetchone()
    if row:
        return json.loads(row[0])
    value = compute()
    with db:
        db.execute(f'insert into {table} values (?,?)',(key,json.dumps(value,ensure_ascii=False)))
    return value


def observe(engine, cap, frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,img = cap.read()
    if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-frame-1)>1:
        raise ValueError(f'Cannot decode source frame {frame}')
    lines,_ = engine(img,use_cls=False)
    return [dict(text=' '.join(text.split()),score=float(score),box=box) for box,text,score in (lines or [])]


def add_screen_text(prompt,text):
    if not text:return prompt
    before,after=prompt.rsplit('Select the best answer',1)
    return before+'Text read from the screen (may contain errors):\n'+text+'\nSelect the best answer'+after


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--qa',action='store_true')
    args=parser.parse_args()
    rows=[r for r in bc.read(BASE/'plan.json')['rows'] if r['task_type']=='OCR Problems']
    src=sqlite3.connect(SOURCE.as_uri()+'?mode=ro',uri=True)
    audits={i:json.loads(s) for i,s in src.execute('select * from audit')}
    refs={i:json.loads(s) for i,s in src.execute("select id,data from qa where arm='B'")}
    src.close()
    assert len(rows)==39 and sum(refs[r['index']]['pred']==audits[r['index']]['gt'] for r in rows)==30
    tokenizer=Tokenizer.from_file(str(bc.MODEL/'tokenizer.json'))
    weights={p.name:bc.sha(p) for p in sorted(MODELS.glob('*.onnx'))}
    assert len(weights)==3
    protocol=bc.signature([bc.sha(__file__),bc.sha(HERE/"screen_text.py"),weights,bc.sha(BASE/'plan.json'),bc.sha(bc.MODEL/'tokenizer.json'),
                           [(r['index'],audits[r['index']],refs[r['index']]) for r in rows]])[:16]
    out=HERE/'results'/protocol
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(out/'checkpoint.sqlite')
    frame_signature=bc.signature([weights,'rapidocr_onnxruntime 1.4.4; ONNX CPU; cls off',bc.sha(BASE/'plan.json')])[:16]
    frame_db=sqlite3.connect(HERE/'results'/('frames-'+frame_signature+'.sqlite'))
    frame_db.execute('create table if not exists frames(id text primary key,data text)')
    for table in ('inputs','qa'):
        db.execute(f'create table if not exists {table}(id text primary key,data text)')
    groups=collections.defaultdict(list)
    for row in rows:groups[row['video_id']].append(row)
    engine=model=proc=codec=None
    answers=[]
    with tqdm(total=39,desc='Paired OCR QA' if args.qa else 'CPU screen OCR') as bar:
        for vid,group in groups.items():
            v=bc.read(BASE/'video_records'/f'{vid}.json')['video']
            directory=bc.local(v['cache_dir'])
            directory=Path(str(directory).replace('/VLM/eval_results/','/VLM/evaluation/results/'))
            video=V/'datasets/VideoMME/video'/(vid+'.mp4')
            st=video.stat()
            assert all(row['video_identity']==dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns) for row in group),video
            bt=v['evidence'][bc.old.PRIMARY]['continuous']['text']
            cap=cv2.VideoCapture(str(video))
            native=None
            try:
                assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-v['fps'])<0.1
                for row in group:
                    idx=row['index'];a=audits[idx];ref=refs[idx]
                    prompt=bc.subtitle_prompt(row,bt)
                    assert bc.signature(prompt)==ref['prompt_hash'] and bc.signature(bt)==a['b_hash']
                    def prepare():
                        nonlocal engine
                        if args.qa:raise RuntimeError('Run CPU preparation first')
                        if engine is None:
                            from rapidocr_onnxruntime import RapidOCR
                            engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
                        observations=[]
                        for f in sorted(set(a['frames'])):
                            lines=sql_store(frame_db,'frames',f'{vid}:{f}',lambda:observe(engine,cap,f))
                            observations.append((f,lines))
                        text=select_text(observations,row['question'],v['fps'],tokenizer)
                        return dict(id=a['id'],video=vid,frames=a['frames'],text=text,tokens=len(tokenizer.encode(text,add_special_tokens=False).ids))
                    inp=sql_store(db,'inputs',idx,prepare)
                    if args.qa:
                        def infer():
                            nonlocal model,native,proc,codec
                            if not inp['text']:return dict(raw=ref['raw'],pred=ref['pred'],origin='identical_B')
                            if model is None:
                                import transformers
                                proc=transformers.AutoProcessor.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True)
                                proc.image_processor.max_pixels=150000;proc.image_processor.min_pixels=3136
                                model=transformers.AutoModelForCausalLM.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0}).eval()
                                codec=importlib.import_module('.codec_video_processing_mage_vl',type(proc).__module__.rsplit('.',1)[0])
                            if native is None:
                                for path,digest in v['cache_files_sha256'].items():assert bc.sha(directory/Path(path).name)==digest
                                native=codec._load_codec_result(directory)
                            fused=bc.render(native,cap,dict(zip(a['slots'],a['frames'])))
                            extended=add_screen_text(prompt,inp['text'])
                            chat=proc.apply_chat_template([dict(role='user',content=[dict(type='video'),dict(type='text',text=extended)])],tokenize=False,add_generation_prompt=True)
                            with patch.object(codec,'process_codec_video',return_value=fused) as loader:
                                x=proc(text=[chat],videos=[str(video)],video_backend='codec',max_pixels=150000,codec_config=dict(bc.old.CODEC,cache_root=directory.parent),return_tensors='pt',padding=True)
                            loader.assert_called_once()
                            assert bc.signature(bc.tids(x['patch_positions'].numpy()))==a['ids_hash']
                            gpu={k:t.to(model.device,dtype=model.dtype) if k=='pixel_values' else t.to(model.device) for k,t in x.items()}
                            with torch.inference_mode(): y=model.generate(**gpu,max_new_tokens=32,do_sample=False)
                            raw=proc.tokenizer.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True).strip()
                            return dict(raw=raw,pred=bc.parse_answer(raw),origin='generated',prompt_hash=bc.signature(extended))
                        import torch
                        ans=sql_store(db,'qa',idx,infer)
                        answers.append(dict(id=a['id'],video=vid,gt=a['gt'],baseline=ref['pred'],**ans))
                    bar.update()
            finally:cap.release()
    stored=[json.loads(s) for s, in db.execute('select data from inputs')]
    assert len(stored)==39 and all(x['tokens']<=256 for x in stored)
    bc.atom(out/'input_summary.json',dict(n=len(stored),with_text=sum(bool(x['text']) for x in stored),
            unique_frames=len({(x['video'],f) for x in stored for f in x['frames']}),baseline_correct=30,models=weights))
    if answers:
        gains=sum(r['baseline']!=r['gt']==r['pred'] for r in answers)
        losses=sum(r['baseline']==r['gt']!=r['pred'] for r in answers)
        summary=dict(n=len(answers),baseline=30,correct=30+gains-losses,gains=gains,losses=losses)
        bc.atom(out/'predictions.json',answers);bc.atom(out/'summary.json',summary)
        print(summary)
    (HERE/"results"/"active.tmp").write_text(protocol);(HERE/"results"/"active.tmp").replace(HERE/"results"/"active")
    print(out,flush=True)


if __name__=='__main__':main()
