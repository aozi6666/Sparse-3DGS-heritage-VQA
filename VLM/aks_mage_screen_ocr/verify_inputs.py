"""CPU integration check for the frozen fused visual input and the actual OCR prompt."""
import importlib
import json
import sqlite3
from unittest.mock import patch

import cv2
from transformers import AutoProcessor
import experiment as e

def main():
    bc=e.bc
    proc=AutoProcessor.from_pretrained(str(bc.MODEL),trust_remote_code=True,local_files_only=True)
    proc.image_processor.max_pixels=150000
    proc.image_processor.min_pixels=3136
    codec=importlib.import_module('.codec_video_processing_mage_vl',type(proc).__module__.rsplit('.',1)[0])
    src=sqlite3.connect(e.SOURCE.as_uri()+'?mode=ro',uri=True)
    audits={i:json.loads(s) for i,s in src.execute('select * from audit')}
    rows={r['index']:r for r in bc.read(e.BASE/'plan.json')['rows']}
    dbfile=e.HERE/'results'/(e.HERE/'results/active').read_text()/'checkpoint.sqlite'
    db=sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)
    entries=list(db.execute('select * from inputs'))
    assert len(entries)==39
    for idx,s in entries:
        inp=json.loads(s);a=audits[idx];vid=a['video'];row=rows[idx]
        v=bc.read(e.BASE/'video_records'/f'{vid}.json')['video']
        directory=e.Path(str(bc.local(v['cache_dir'])).replace('/VLM/eval_results/','/VLM/evaluation/results/'))
        video=e.V/'datasets/VideoMME/video'/(vid+'.mp4')
        cap=cv2.VideoCapture(str(video))
        try:
            fused=bc.render(codec._load_codec_result(directory),cap,dict(zip(a['slots'],a['frames'])))
        finally:cap.release()
        prompt=bc.subtitle_prompt(row,v['evidence'][bc.old.PRIMARY]['continuous']['text'])
        prompt=e.add_screen_text(prompt,inp['text'])
        chat=proc.apply_chat_template([dict(role='user',content=[dict(type='video'),dict(type='text',text=prompt)])],tokenize=False,add_generation_prompt=True)
        with patch.object(codec,'process_codec_video',return_value=fused) as loader:
            x=proc(text=[chat],videos=[str(video)],video_backend='codec',max_pixels=150000,codec_config=dict(bc.old.CODEC,cache_root=directory.parent),return_tensors='pt',padding=True)
        loader.assert_called_once()
        assert bc.signature(bc.tids(x['patch_positions'].numpy()))==a['ids_hash']
        assert inp['tokens']<=256
    print('Real processor, prompt, fused canvas verified on CPU:',len(entries))
if __name__=='__main__':main()
