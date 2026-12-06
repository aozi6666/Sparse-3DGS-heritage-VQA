import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np
from protocol import CORE,TIMED,TEXT

OCR_ARMS=(*TEXT,'fixed20','fixed20_ocr','fixed20_srt','fixed20_srt_ranked','ranked_matched_gate','fixed20_srt_ocr')
OCR_PAIRS=(('fixed20_srt_ocr','fixed20_srt'),('fixed20_srt_ocr','fixed20_srt_ranked'),
           ('fixed20_srt_ocr','ranked_matched_gate'),('fixed20_ocr','fixed20'),('ocr_only','question_only'),
           ('srt_only','question_only'),('srt_ocr_only','srt_only'),('fixed20_srt_ocr','srt_ocr_only'),
           ('fixed20_srt','srt_only'),('fixed20_srt_ocr','fixed20_ocr'))

def table(path,rows):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def accuracy(db,out,groups):
    records={(i,a):json.loads(t) for i,a,t in db.execute('select id,arm,data from qa')}
    ids={q['id']:q for group in groups.values() for q in group}
    assert len(records)==41400
    for i,q in ids.items():
        origin='short4' if q['duration']=='short' else 'fixed20'
        records[i,'adaptive']=dict(records[i,origin],arm='adaptive',origin=origin)
        # Match the proposed selector's decision to add text, preserving the comparator's wording.
        source='fixed20_srt_ranked' if records[i,'fixed20_srt_ocr']['ocr_tokens'] else 'fixed20_srt'
        records[i,'ranked_matched_gate']=dict(records[i,source],arm='ranked_matched_gate',origin=source)
    tmp=out/'predictions.tmp'
    with tmp.open('w') as f:
        for i in sorted(ids):
            for arm in (*CORE,'adaptive','ranked_matched_gate'):
                f.write(json.dumps(records[i,arm],ensure_ascii=False)+'\n')
    tmp.replace(out/'predictions.jsonl')
    pairs=[('fixed20',a) for a in ('rgb32','codec','pure_aks','uniform_slots','top_slots')]+[
           ('adaptive','fixed20'),('codec_srt','codec'),('fixed20_srt','fixed20'),
           ('fixed20_srt','codec_srt'),*OCR_PAIRS]
    summary=[];paired=[]
    for split in ('all2700','new1986','old714'):
        for d in ('overall','short','medium','long'):
            keys=[i for i,q in ids.items() if (split=='all2700' or q['split']==split) and (d=='overall' or q['duration']==d)]
            for arm in (*CORE,'adaptive','ranked_matched_gate'):
                rows=[records[i,arm] for i in keys]
                summary.append(dict(split=split,duration=d,arm=arm,n=len(keys),correct=sum(r['correct'] for r in rows),
                    accuracy_pct=100*mean(r['correct'] for r in rows),unparsed=sum(not r['pred'] for r in rows),
                    mean_visual_tokens=mean(r['visual_tokens'] for r in rows),mean_replaced=mean(r['replaced'] for r in rows),
                    mean_subtitle_tokens=mean(r['subtitle_tokens'] for r in rows),mean_ocr_tokens=mean(r['ocr_tokens'] for r in rows)))
            for arm,ref in pairs:
                diffs=[int(records[i,arm]['correct'])-int(records[i,ref]['correct']) for i in keys]
                paired.append(dict(split=split,duration=d,arm=arm,reference=ref,n=len(keys),gains=diffs.count(1),
                                   losses=diffs.count(-1),delta_pp=100*mean(diffs)))
    table(out/'accuracy.csv',summary);table(out/'paired.csv',paired)
    table(out/'ocr_main.csv',[r for r in summary if r['arm'] in OCR_ARMS])
    table(out/'ocr_paired.csv',[r for r in paired if (r['arm'],r['reference']) in OCR_PAIRS])

def timing(db,out):
    units=[json.loads(t) for t, in db.execute('select data from timing order by video,arm')]
    assert len(units)==180
    summary=[]
    for arm in TIMED:
        for d in ('overall','short','medium','long'):
            videos=[v for v in units if v['arm']==arm and (d=='overall' or v['duration']==d)]
            rows=[r for v in videos for r in v['questions']]
            summary.append(dict(arm=arm,duration=d,videos=len(videos),n=len(rows),accuracy_pct=100*mean(r['correct'] for r in rows),
                   amortized_s=sum(v['e2e_s'] for v in videos)/len(rows),mean_shared_preprocess_s=mean(v['preprocess_s'] for v in videos),
                   mean_generate_s=mean(r['generate_s'] for r in rows),mean_visual_tokens=mean(r['visual_tokens'] for r in rows),
                   p50_question_s=np.percentile([r['question_s'] for r in rows],50),p90_question_s=np.percentile([r['question_s'] for r in rows],90)))
    table(out/'timing.csv',summary)
    p=out/'timing_records.tmp';p.write_text(json.dumps(units,ensure_ascii=False));p.replace(out/'timing_records.json')
