"""Frozen full-dataset protocol. Historical predictions never enter inference."""
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
V = HERE.parent
DATA = V / 'datasets/VideoMME'
MODEL = V / 'mage_vl/models'
AKS = V / 'vendor/AKS'
OCR = V / 'aks_mage_screen_ocr'
PRACTICAL = V / 'mage_vl/practical'
sys.path[:0] = [str(PRACTICAL), str(V/'aks_mage_budget_final'), str(OCR/'grounded_blocks')]
from subtitle_common import parse_srt, subtitle_prompt
from continuous_common import continuous_evidence, timestamp
from practical_common import parse_answer

TEXT = ('question_only','srt_only','ocr_only','srt_ocr_only')
OCR_EXTRA = (*TEXT,'fixed20_ocr','fixed20_srt_ranked')
CORE = ('rgb32', 'codec', 'pure_aks', 'fixed20', 'uniform_slots', 'top_slots',
        'codec_srt', 'fixed20_srt', 'fixed20_srt_ocr', *OCR_EXTRA)
TIMED = ('rgb32', 'rgb64', 'codec', 'fixed20', 'adaptive')
PARQUET = DATA/'videomme/test-00000-of-00001.parquet'
LABELS = AKS/'datasets/videomme/videomme.json'
FRAMES = AKS/'outscores/videomme/blip/frames.json'
SCORES = AKS/'outscores/videomme/blip/scores.json'
PICKS = AKS/'selected_frames/videomme/blip/videomme_32.json'
OLD = V/'aks_mage/questions.json'

def arms(q):
    return CORE + (('short4',) if q['duration']=='short' else ())

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4<<20), b''):
            h.update(block)
    return h.hexdigest()

def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def subtitles(vid):
    file = DATA/'subtitle'/f'{vid}.srt'
    if not file.exists():
        return [], 'missing', []
    text = file.read_text(encoding='utf-8-sig')
    corrections = []
    # These release-specific exceptions affect six cues in five videos. Preserve
    # surrounding cues and their numbering. An unusable interval gets empty text.
    pattern = re.compile(r'(?m)^(\d+)[ \t]*\n([^\n]* --> [^\n]*)\n([\s\S]*?)(?=\n\d+[ \t]*\n[^\n]* --> |\Z)')
    def fix(match):
        number, stamp, body = match.groups()
        if stamp == '00:12:12,320 --> 00:12:16,.820':
            corrections.append([number,stamp,'normalize decimal separator'])
            return f'{number}\n{stamp.replace(",.",",")}\n{body}'
        if stamp.endswith(' --> 1193:02:47,295') or stamp=='00:09:29,635 --> 00:09:29,635':
            corrections.append([number,stamp,'omit cue with unusable interval'])
            return f'{number}\n00:00:00,000 --> 00:00:00,001\n\n'
        return match.group()
    if vid in {'AkHbB9GuCkE','leG0U5wzGlA','yG0W82PGAcQ','0eJvnKwGThw','u4TU2A7eVj8'}:
        text = pattern.sub(fix, text)
    cues = parse_srt(text)
    return cues, 'available' if any(c['text'] for c in cues) else 'empty', corrections

def srt_evidence(native, cues, status, fps, tok):
    ids = np.unique(native['src_positions'][...,0])
    times = np.rint(ids[ids>=0]/fps*1_000_000).astype(np.int64)
    # Half-open intervals, including overlaps, identical to the historical align().
    hits = [c for c in cues if c['text'] and np.searchsorted(times,c['start_ms']*1000)
            < np.searchsorted(times,c['end_ms']*1000)]
    aligned = dict(selected_cues=hits,status='used' if hits else ('no_hit' if status=='available' else status))
    count=lambda t:len(tok.encode(t,add_special_tokens=False))
    try:
        evidence=continuous_evidence(aligned,cues,count,32768)
    except ValueError as err:
        if '已超预算' not in str(err):raise
        # Historical code stops if the hit cues alone exceed the budget. In
        # that case retain whole, uniformly spaced hit cues, log exactly which.
        def sparse(n):
            idx=np.rint(np.linspace(0,len(hits)-1,n)).astype(int) if n!=1 else [len(hits)//2]
            chosen=[hits[j] for j in idx]
            text='\n'.join(f"S{c['cue_id']} [{timestamp(c['start_ms'])} --> {timestamp(c['end_ms'])}] {c['text']}" for c in chosen)
            return text,[c['cue_id'] for c in chosen],count(text)
        low,high=0,len(hits)
        while low<high:
            mid=(low+high+1)//2
            if sparse(mid)[2]<=32768:low=mid
            else:high=mid-1
        text,kept,length=sparse(low)
        assert length<=32768
        return dict(text=text,text_tokens=length,status='anchor_overflow_uniform',kept_cue_ids=kept,original_hits=len(hits))
    return {k:evidence[k] for k in ('text','status','text_tokens','omitted_neighbor_ids')}

def load_population():
    labels, frames, scores, picks = map(read,(LABELS,FRAMES,SCORES,PICKS))
    lookup = {r['question_id']:i for i,r in enumerate(labels)}
    rows = pq.read_table(PARQUET).to_pylist()
    old_rows = read(OLD)
    old = {r['id']:r for r in old_rows}
    assert len(rows)==len(lookup)==len(labels)==len(scores)==len(picks)==len(frames)==2700
    assert {r['question_id'] for r in rows}==lookup.keys() and len(old)==714
    groups = collections.defaultdict(list)
    geometry, metadata, exceptions = {}, {}, {}
    for r in tqdm(rows,desc='CPU protocol',unit='q',mininterval=3):
        qid, vid = r['question_id'], r['videoID']
        i = lookup[qid]
        assert all(r[k]==labels[i][k] for k in ('question','videoID','options','answer')),qid
        assert len(r['options'])==4 and all(s.startswith(chr(65+j)+'.') for j,s in enumerate(r['options']))
        if vid not in geometry:
            path = DATA/'video'/f'{vid}.mp4'
            cap = cv2.VideoCapture(str(path))
            try:
                count,fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),cap.get(cv2.CAP_PROP_FPS)
                assert cap.isOpened() and count>=32 and fps>0,vid
            finally:
                cap.release()
            geometry[vid] = count,fps
            _,status,corrections = subtitles(vid)
            if corrections: exceptions[vid] = corrections
            st = path.stat()
            srt = DATA/'subtitle'/f'{vid}.srt'
            metadata[vid] = dict(count=count,fps=fps,bytes=st.st_size,mtime_ns=st.st_mtime_ns,
                                 subtitle_sha256=sha(srt) if srt.exists() else None,subtitle_status=status)
        count,fps = geometry[vid]
        ids = list(map(int,frames[i]))
        values = list(map(float,scores[i]))
        chosen = sorted(set(map(int,picks[i])))
        assert len(ids)==len(values) and ids==sorted(set(ids)) and len(ids)>=2 and all(map(math.isfinite,values)),qid
        lookup_scores = dict(zip(ids,values))
        assert set(chosen)<=lookup_scores.keys() and 0<len(chosen)<=32 and 0<=chosen[0]<=chosen[-1]<count,qid
        step=ids[1]
        assert ids==list(range(0,len(ids)*step,step)) and abs(step-fps)<=1.1 and abs(count-len(ids)*step)<=max(2*step,count*.005),qid
        ranked = [[] for _ in range(4)]
        for f in chosen:
            ranked[4*f//count].append([f,lookup_scores[f]])
        for quarter in ranked:
            quarter.sort(key=lambda x:-x[1])
        pool = [f for f in ids if 0<=f<count]
        top = sorted(pool,key=lambda f:(-lookup_scores[f],f))[:20]
        q = dict(id=qid,video=vid,duration=r['duration'],question=r['question'],options=r['options'],
                 bodies=[s[2:] for s in r['options']], answer=r['answer'],task=r['task_type'],
                 split='old714' if qid in old else 'new1986',ranked=ranked,pure=chosen,pool=pool,top=top)
        if qid in old:
            assert all(q[k]==old[qid][k] for k in ('video','duration','options','question','answer')),qid
        groups[vid].append(q)
    assert len(groups)==900 and all(len(g)==3 and len({q['split'] for q in g})==1 for g in groups.values())
    assert sum(g[0]['split']=='old714' for g in groups.values())==238
    assert collections.Counter(g[0]['duration'] for g in groups.values())==dict(short=300,medium=300,long=300)
    return groups,metadata,exceptions

def timing_sample(groups):
    rng = random.Random(20261205)
    chosen=[]
    for duration in ('short','medium','long'):
        pool=sorted(v for v,g in groups.items() if g[0]['split']=='new1986' and g[0]['duration']==duration)
        chosen.extend(rng.sample(pool,12))
    rng.shuffle(chosen)
    return {v:rng.sample(TIMED,len(TIMED)) for v in chosen}

def layouts(native,q,k):
    # Derive historical K=4 collision winners from the *current* native patch geometry.
    # This is the same nested temporal-quarter allocation as aks_mage_budget_final/sampling.py.
    from sampling import plans
    pos = native['src_positions'].reshape(len(native['images']),-1,3)[:,:,0]
    active = np.flatnonzero((pos>=0).all(axis=1))
    winners={}
    if len(active)>1:
        source=pos[active]
        med,lo,hi=np.median(source,axis=1),source.min(axis=1),source.max(axis=1)
        choices=[]
        for quarter in q['ranked']:
            if quarter:
                f=quarter[0][0]
                j=int(np.lexsort((abs(med-f),np.maximum(0,np.maximum(lo-f,f-hi))))[0])
                if j:choices.append((abs(med[j]-f),int(active[j]),f))
        for _,s,f in sorted(choices):
            if len(winners)<max(1,len(active)//8):winners.setdefault(s,f)
    return plans(native,q['ranked'],list(winners.values()))[k]

def control(layout,q,arm):
    ordered=sorted(layout,key=lambda slot:(layout[slot],slot))
    n=len(ordered)
    if n==0:return {}
    if arm=='uniform_slots':
        pool=q['pool']
        idx=[len(pool)//2] if n==1 else np.rint(np.linspace(0,len(pool)-1,n)).astype(int)
        frames=[pool[j] for j in idx]
    else:
        frames=sorted(q['top'][:n])
    assert len(frames)==len(set(frames))==n
    return dict(zip(ordered,frames))
