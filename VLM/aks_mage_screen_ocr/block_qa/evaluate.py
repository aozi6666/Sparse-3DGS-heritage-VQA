"""Paired evaluation with frozen B subtitles, K=20 visuals and revised OCR."""
import argparse
import fcntl
import importlib
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

import cv2
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import experiment as e
bc = e.bc

def processor_input(proc, codec, row, record, audit, video, prompt):
    directory = Path(str(bc.local(record['cache_dir'])).replace('/VLM/eval_results/', '/VLM/evaluation/results/'))
    for path, digest in record['cache_files_sha256'].items():
        assert bc.sha(directory / Path(path).name) == digest
    cap = cv2.VideoCapture(str(video))
    try:
        assert cap.isOpened()
        fused = bc.render(codec._load_codec_result(directory), cap, dict(zip(audit['slots'], audit['frames'])))
    finally:
        cap.release()
    chat = proc.apply_chat_template([dict(role='user', content=[dict(type='video'), dict(type='text', text=prompt)])],
                                    tokenize=False, add_generation_prompt=True)
    with patch.object(codec, 'process_codec_video', return_value=fused) as loader:
        batch = proc(text=[chat], videos=[str(video)], video_backend='codec', max_pixels=150000,
                     codec_config=dict(bc.old.CODEC, cache_root=directory.parent), return_tensors='pt', padding=True)
    loader.assert_called_once()
    assert bc.signature(bc.tids(batch['patch_positions'].numpy())) == audit['ids_hash'], row['index']
    return batch

def paired(rows, key):
    return dict(correct=sum(r['pred']==r['gt'] for r in rows),
                gains=sum(r[key]!=r['gt']==r['pred'] for r in rows),
                losses=sum(r[key]==r['gt']!=r['pred'] for r in rows))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    check=parser.parse_args().check
    inputs=bc.read(HERE/'results/inputs.json')
    old=e.HERE/'results/a892dad98c2b24d8'
    old_rows={r['id']:r for r in bc.read(old/'predictions.json')}
    rows=[r for r in bc.read(e.BASE/'plan.json')['rows'] if r['task_type']=='OCR Problems']
    assert len(rows)==len(inputs)==len(old_rows)==39 and {r['index'] for r in rows}==set(inputs)
    src=sqlite3.connect(e.SOURCE.as_uri()+'?mode=ro',uri=True)
    audits={i:json.loads(s) for i,s in src.execute('select * from audit') if i in inputs}
    refs={i:json.loads(s) for i,s in src.execute("select id,data from qa where arm='B'") if i in inputs}
    manifest=dict(inputs=bc.signature(inputs), frozen=bc.signature([audits,refs,old_rows]),
                  sources={p.name:bc.sha(p) for p in [Path(__file__),HERE/'prepare.py',Path(e.__file__),
                      Path(bc.__file__),e.BASE/'plan.json',bc.MODEL/'tokenizer.json',
                      e.HERE/'cpu_block_audit/audit.py',e.HERE/'screen_text.py']})
    out=HERE/'results'/bc.signature(manifest)[:16]
    out.mkdir(exist_ok=True)
    print('Results:',out,flush=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bc.atom(out/'manifest.json',manifest)
    db=sqlite3.connect(out/'checkpoint.sqlite')
    db.execute('create table if not exists qa(id text primary key,data text not null)')
    saved={i:json.loads(s) for i,s in db.execute('select * from qa')}
    assert set(saved)<=set(inputs)
    import transformers
    import torch
    proc=transformers.AutoProcessor.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True)
    proc.image_processor.max_pixels=150000
    proc.image_processor.min_pixels=3136
    codec=importlib.import_module('.codec_video_processing_mage_vl',type(proc).__module__.rsplit('.',1)[0])
    model=None
    with tqdm(total=len(rows),initial=0 if check else len(saved),desc='CPU input check' if check else 'Paired OCR QA') as bar:
        for row in rows:
            idx=row['index']
            if not check and idx in saved:
                continue
            inp=inputs[idx]
            a=audits[idx]
            vid=a['video']
            assert (vid,a['frames'],a['id'])==(inp['video'],inp['frames'],inp['id'])
            baseline=refs[idx]
            old_pred=old_rows[a['id']]
            assert (old_pred['video'],old_pred['gt'],old_pred['baseline'])==(vid,a['gt'],baseline['pred'])
            record=bc.read(e.BASE/'video_records'/f'{vid}.json')['video']
            video=e.V/'datasets/VideoMME/video'/(vid+'.mp4')
            st=video.stat()
            assert row['video_identity']==dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)
            original=bc.subtitle_prompt(row,record['evidence'][bc.old.PRIMARY]['continuous']['text'])
            assert bc.signature(original)==baseline['prompt_hash']
            prompt=e.add_screen_text(original,inp['text'])
            digest=bc.signature(prompt)
            reuse=baseline if not inp['text'] else old_pred if digest==old_pred.get('prompt_hash') else None
            if check or reuse is None:
                batch=processor_input(proc,codec,row,record,a,video,prompt)
            if not check:
                if reuse is None:
                    if model is None:
                        model=transformers.AutoModelForCausalLM.from_pretrained(str(bc.MODEL),trust_remote_code=True,
                            local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0}).eval()
                    gpu={k:t.to(model.device,dtype=model.dtype) if k=='pixel_values' else t.to(model.device) for k,t in batch.items()}
                    with torch.inference_mode():
                        y=model.generate(**gpu,max_new_tokens=32,do_sample=False)
                    raw=proc.tokenizer.decode(y[0,batch['input_ids'].shape[1]:],skip_special_tokens=True).strip()
                    pred=bc.parse_answer(raw)
                else:
                    raw,pred=reuse['raw'],reuse['pred']
                result=dict(id=a['id'],video=vid,gt=a['gt'],baseline=baseline['pred'],old_ocr=old_pred['pred'],
                            raw=raw,pred=pred,tokens=inp['tokens'],prompt_hash=digest,reused=reuse is not None)
                with db:
                    db.execute('insert into qa values(?,?)',(idx,json.dumps(result)))
                saved[idx]=result
            bar.update()
    if check:
        print('Validated all 39 inputs on CPU.')
    else:
        results=[saved[row['index']] for row in rows]
        summary=dict(n=len(results),vs_baseline=paired(results,'baseline'),vs_old_ocr=paired(results,'old_ocr'))
        bc.atom(out/'predictions.json',results)
        bc.atom(out/'summary.json',summary)
        print(summary)

if __name__=='__main__':
    main()
