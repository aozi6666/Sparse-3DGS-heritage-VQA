"""Process one video at a time. No decoded images cross the scratch-directory boundary."""
import importlib
import json
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

from protocol import (MODEL,V,OCR,TEXT,subtitles,srt_evidence,layouts,control,
                      subtitle_prompt,parse_answer,signature)
from render import pure_frames, render
from blocks import select
sys.path[:0]=[str(OCR),str(OCR/'runtime')]
from experiment import observe,add_screen_text
from screen_text import select_text
from rapidocr_onnxruntime import RapidOCR

class Engine:
    def __init__(self,generate):
        self.proc=AutoProcessor.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
        self.vp=self.proc.video_processor
        self.vp.max_pixels=self.proc.image_processor.max_pixels=150000
        self.vp.min_pixels=self.proc.image_processor.min_pixels=3136
        self.codec=importlib.import_module('.codec_video_processing_mage_vl',type(self.proc).__module__.rsplit('.',1)[0])
        self.rgb=importlib.import_module(type(self.vp).__module__)
        self.model=None
        if generate:
            if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for full inference')
            self.model=AutoModelForCausalLM.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True,
                        torch_dtype=torch.bfloat16,device_map={'':0}).eval()
        self.ocr=None

    def answer(self,path,payload,cfg,prompt,rgb_n):
        start=perf_counter()
        proc=self.proc
        chat=proc.apply_chat_template([{'role':'user','content':[{'type':'video'},{'type':'text','text':prompt}]}],
                                       tokenize=False,add_generation_prompt=True)
        if rgb_n:
            with patch.object(self.rgb,'extract_video_frames_to_pil',return_value=payload) as used:
                x=proc(text=[chat],videos=[str(path)],video_backend='frames',num_frames=rgb_n,padding=True,return_tensors='pt')
        else:
            with patch.object(self.codec,'process_codec_video',return_value=payload) as used:
                x=proc(text=[chat],videos=[str(path)],video_backend='codec',codec_config=cfg,max_pixels=150000,padding=True,return_tensors='pt')
        used.assert_called_once()
        grid=x['image_grid_thw']
        n=int((x['input_ids']==proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())
        patches=int(grid.prod(dim=1).sum())
        assert 4*n==patches==len(x['patch_positions'])
        if rgb_n: assert len(grid)==rgb_n and int(grid[:,0].sum())==rgb_n
        result=dict(visual_tokens=n,input_tokens=int(x['input_ids'].shape[1]),prompt_hash=signature(prompt))
        return self.generate(x,result,start)

    def text_answer(self,prompt):
        start=perf_counter()
        chat=self.proc.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt}]}],
                                           tokenize=False,add_generation_prompt=True)
        x=self.proc.tokenizer(chat,return_tensors='pt')
        for marker in ('<|image_pad|>','<|video_pad|>'):
            assert not (x.input_ids==self.proc.tokenizer.convert_tokens_to_ids(marker)).any()
        result=dict(visual_tokens=0,input_tokens=int(x.input_ids.shape[1]),prompt_hash=signature(prompt))
        return self.generate(x,result,start)

    def generate(self,x,result,start):
        if self.model is None:return result
        x=x.to(self.model.device)
        if 'pixel_values' in x:x['pixel_values']=x['pixel_values'].to(self.model.dtype)
        torch.cuda.synchronize()
        result['processor_transfer_s']=perf_counter()-start
        start=perf_counter()
        with torch.inference_mode(): y=self.model.generate(**x,max_new_tokens=32,do_sample=False)
        torch.cuda.synchronize()
        result['generate_s']=perf_counter()-start
        tokens=y[0,x['input_ids'].shape[1]:]
        raw=self.proc.tokenizer.decode(tokens,skip_special_tokens=True).strip()
        return dict(result,raw=raw,pred=parse_answer(raw),output_tokens=len(tokens))

class Video:
    def __init__(self,engine,vid,meta,cache,db):
        self.e=engine
        self.path=V/'datasets/VideoMME/video'/f'{vid}.mp4'
        self.meta,self.vid,self.db=meta,vid,db
        self.cfg=dict(engine='hevc',target_canvas=32,patch=16,cache_root=cache)
        self.cap=None
        self.cache={}
        self.cost={}
        self.sub=None

    def close(self):
        if self.cap is not None:self.cap.release()

    def reader(self):
        if self.cap is None:
            self.cap=cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():raise OSError(self.path)
        return self.cap

    def source(self,n):
        if n not in self.cache:
            start=perf_counter()
            if n:
                vp=self.e.vp
                value=self.e.rgb.extract_video_frames_to_pil(str(self.path),max_frames=n,fixed_num_frames=n,
                       patch_size=vp.patch_size,min_pixels=vp.min_pixels,max_pixels=vp.max_pixels,resize_frames=True)
                assert len(value[0])==len(set(value[1].tolist()))==n,self.vid
            else:
                cfg={**self.e.proc._codec_config_defaults,**self.cfg,'max_pixels':150000}
                value=self.e.codec.process_codec_video(str(self.path),self.e.codec.CodecConfig(**cfg))
            self.cost[n]=perf_counter()-start
            self.cache[n]=value
        return self.cache[n]

    def subtitle(self,native):
        if self.sub is None:
            cues,status,_=subtitles(self.vid)
            self.sub=srt_evidence(native,cues,status,self.meta['fps'],self.e.proc.tokenizer)
        return self.sub

    def evidence(self,q,layout):
        observed={}
        for slot,f in layout.items():
            hit=self.db.execute('select data from frames where video=? and frame=?',(self.vid,f)).fetchone()
            if hit:lines=json.loads(hit[0])
            else:
                if self.e.ocr is None:self.e.ocr=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
                lines=observe(self.e.ocr,self.reader(),f)
                with self.db:self.db.execute('insert into frames values(?,?,?)',(self.vid,f,json.dumps(lines)))
            observed[f]=(slot,lines)
        fps=self.meta['fps']
        return select(q['question'],observed,fps,self.meta['count']/fps,self.e.proc.tokenizer.backend_tokenizer)

    def modality(self,q,arm):
        """Keep the evidence identical across modality ablations, including empty evidence."""
        start=perf_counter()
        saved={a:json.loads(s) for a,s in self.db.execute(
            'select arm,data from qa where id=?',(q['id'],))}
        ground=saved['fixed20_srt_ocr']
        layout=dict(zip(ground['slots'],ground['frames'],strict=True))
        blocks=ground['blocks']
        screen='\n'.join(f"[{b['time']:.1f}s, canvas {b['slot']+1}] {b['text']}"
                         for b in sorted(blocks,key=lambda b:(b['frame'],b['box'][1])))
        sub=json.loads(self.db.execute('select data from subtitle where video=?',(self.vid,)).fetchone()[0])
        def prompt(s,o):
            return add_screen_text(subtitle_prompt(q,s),o)
        assert signature(prompt(sub['text'],screen))==ground['prompt_hash']
        ranked=arm=='fixed20_srt_ranked'
        if ranked:
            observations=[]
            for frame in sorted(layout.values()):
                row=self.db.execute('select data from frames where video=? and frame=?',(self.vid,frame)).fetchone()
                if row is None:raise ValueError(f'Missing OCR observation {self.vid}:{frame}')
                observations.append((frame,json.loads(row[0])))
            screen=select_text(observations,q['question'],self.meta['fps'],self.e.proc.tokenizer.backend_tokenizer)
        use_screen=arm in ('ocr_only','srt_ocr_only','fixed20_ocr','fixed20_srt_ranked')
        use_sub=arm in ('srt_only','srt_ocr_only','fixed20_srt_ranked')
        screen=screen if use_screen else ''
        question_prompt=prompt(sub['text'] if use_sub else '',screen)
        digest=signature(question_prompt)
        text_only=arm in TEXT
        # The text branch has no vision placeholder. The visual branch may reuse only the exact K20 layout.
        candidates=TEXT if text_only else ('fixed20','fixed20_srt','fixed20_srt_ocr','fixed20_ocr')
        match=next((a for a in candidates if a in saved and saved[a]['prompt_hash']==digest and
                   (text_only or (saved[a]['slots']==ground['slots'] and saved[a]['frames']==ground['frames']))),None)
        render_s=0.
        if match is not None:
            inference={k:v for k,v in saved[match].items() if k in
                       ('input_tokens','visual_tokens','prompt_hash','pred','raw','output_tokens')}
            inference.update(origin='identical_'+match,generate_s=None,processor_transfer_s=None)
        elif text_only:
            inference=self.e.text_answer(question_prompt)
        else:
            native=self.source(0)
            t=perf_counter()
            payload=render(native,self.reader(),layout) if layout else native
            render_s=perf_counter()-t
            inference=self.e.answer(self.path,payload,self.cfg,question_prompt,0)
        inference.setdefault('origin','generated' if self.e.model is not None else 'cpu_input_check')
        n=len(self.e.proc.tokenizer.encode(screen,add_special_tokens=False))
        assert n<=256 and (inference['visual_tokens']==0)==text_only
        if use_screen and not ranked:assert n==ground['ocr_tokens']
        return dict(inference,id=q['id'],video=q['video'],duration=q['duration'],split=q['split'],task=q['task'],
                    arm=arm,answer=q['answer'],correct=inference.get('pred')==q['answer'],
                    slots=[] if text_only else list(layout),frames=[] if text_only else list(layout.values()),
                    budget=0 if text_only else 20,replaced=0 if text_only else len(layout),ocr_text=screen,
                    subtitle_status=sub['status'] if use_sub else 'off',subtitle_tokens=sub['text_tokens'] if use_sub else 0,
                    ocr_tokens=n,question_s=perf_counter()-start,render_s=render_s)

    def evaluate(self,q,arm,prior=None):
        rgb_n=int(arm[3:]) if arm in ('rgb32','rgb64') else 0
        source=self.source(rgb_n)
        start=perf_counter()
        k=4 if arm=='short4' or (arm=='adaptive' and q['duration']=='short') else 20
        if arm in ('codec','codec_srt','pure_aks','rgb32','rgb64'):k=0
        layout=layouts(source,q,k) if k else {}
        if arm in ('uniform_slots','top_slots'):layout=control(layout,q,arm)
        plan_s=perf_counter()-start
        sub=self.subtitle(source) if '_srt' in arm else {'text':'','text_tokens':0,'status':'off'}
        text,blocks='',[]
        ocr_s=0.
        if arm=='fixed20_srt_ocr':
            t=perf_counter();text,blocks=self.evidence(q,layout);ocr_s=perf_counter()-t
        prompt=add_screen_text(subtitle_prompt(q,sub['text']),text)
        extra=dict(slots=list(layout),frames=list(layout.values()),budget=k,replaced=len(layout),plan_s=plan_s,
                   subtitle_status=sub['status'],subtitle_tokens=sub['text_tokens'],ocr_s=ocr_s,blocks=blocks,
                   ocr_tokens=len(self.e.proc.tokenizer.encode(text,add_special_tokens=False)),shared_video_s=self.cost[rgb_n])
        if rgb_n: extra['frames']=source[1].tolist()
        if arm=='pure_aks': extra['frames']=q['pure']
        # The only QA reuse is a verified identical fused visual layout and byte-identical prompt.
        if arm=='fixed20_srt_ocr' and not text and prior is not None:
            assert prior['arm']=='fixed20_srt' and prior['id']==q['id'] and prior['prompt_hash']==signature(prompt)
            assert prior['slots']==extra['slots'] and prior['frames']==extra['frames']
            inference={key:prior[key] for key in ('input_tokens','visual_tokens','prompt_hash','pred','raw','output_tokens')}
            inference.update(origin='identical_fixed20_srt',generate_s=None,processor_transfer_s=None,render_s=0.)
        else:
            t=perf_counter()
            if arm=='pure_aks':payload=pure_frames(source,self.reader(),q['pure'])
            elif layout:payload=render(source,self.reader(),layout)
            else:payload=source
            render_s=perf_counter()-t
            inference=self.e.answer(self.path,payload,self.cfg,prompt,rgb_n)
            inference.update(origin='generated' if self.e.model is not None else 'cpu_input_check',render_s=render_s)
        return dict(inference,**extra,id=q['id'],video=q['video'],duration=q['duration'],split=q['split'],
                    task=q['task'],arm=arm,answer=q['answer'],correct=inference.get('pred')==q['answer'],
                    question_s=perf_counter()-start)
