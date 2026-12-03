"""CPU-only spatial text block audit on frozen OCR frames. No answer choices enter selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections, hashlib,json,re,sqlite3,sys,statistics,fcntl
from pathlib import Path
import cv2
from tokenizers import Tokenizer
from rapidocr_onnxruntime import RapidOCR
from tqdm import tqdm

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
V=BASE.parent
sys.path.insert(0,str(BASE))
from screen_text import geometry, terms

def read(p):return json.loads(p.read_text())
def ro(p):return sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
def valid(l):return l['score']>=.80 and re.search(r'\w',l['text']) and not re.search(r'<\||\|>|__PRACTICAL_',l['text'])
def regions(lines):
    ls=[l for l in lines if valid(l)]
    boxes=[geometry(l) for l in ls]
    for i,(x,y,r,b) in enumerate(boxes):
        h=max(4,b-y);cx=(x+r)/2
        ids=[]
        for j,(xx,yy,rr,bb) in enumerate(boxes):
            if max(yy-b,y-bb,0)<=2*h and max(xx-r,x-rr,0)<=4*h and .33*h<=bb-yy<=3*h:
                ids.append(j)
        ids.sort(key=lambda j:abs((boxes[j][1]+boxes[j][3]-y-b)/2)/h+abs((boxes[j][0]+boxes[j][2])/2-cx)/(5*h))
        ids=sorted(ids[:12],key=lambda j:(round((boxes[j][1]+boxes[j][3])/(2*h)),boxes[j][0]))
        yield [ls[j] for j in ids]

def blocktext(block):return ' | '.join(dict.fromkeys(l['text'] for l in block))
def rank(block,q):
    text=blocktext(block)
    norm=lambda s:re.sub(r'[^a-z0-9]+','',s.casefold())
    content=norm(text)
    match=sum(len(w)>=3 and norm(w) in content for w in terms(q))
    labels=any(re.search('[a-zA-Z]{2}',l['text']) for l in block)
    nums=any(re.search(r'\d',l['text']) for l in block)
    return (match,int(labels and nums),min(6,len(block)),statistics.mean(l['score'] for l in block))

def select(obs,q,fps,tok):
    pool=[];seen=set();chosen=[];used=collections.Counter()
    for f,ls in obs:
        for block in regions(ls):
            pool.append((rank(block,q),f,blocktext(block)))
    for _,f,text in sorted(pool,key=lambda r:r[0],reverse=True):
        if text.casefold() in seen or used[f]>=2:continue
        trial=sorted(chosen+[(f,text)])
        rendered='\n'.join(f'[{i/fps:.1f}s] {s}' for i,s in trial)
        if len(tok.encode(rendered,add_special_tokens=False).ids)<=256:
            chosen=trial;seen.add(text.casefold());used[f]+=1
    return '\n'.join(f'[{i/fps:.1f}s] {s}' for i,s in chosen)

def crop_read(cap,f,lines,q,ocr):
    h=cap.get(cv2.CAP_PROP_FRAME_HEIGHT);w=cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    candidates=[]
    for blk in regions(lines):
        bounds=[geometry(l) for l in blk];x=min(b[0] for b in bounds);y=min(b[1] for b in bounds)
        r=max(b[2] for b in bounds);b=max(k[3] for k in bounds)
        if len(blk)<2 or statistics.median(k[3]-k[1] for k in bounds)>.055*h or (r-x)*(b-y)>.25*w*h:continue
        pad=max(12,int((b-y)*.35))
        candidates.append((rank(blk,q),(max(0,int(x)-pad),max(0,int(y)-pad),min(int(w),int(r)+pad),min(int(h),int(b)+pad))))
    if not candidates:return []
    _,(x,y,r,b)=max(candidates)
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read()
    assert ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-f-1)<=1
    roi=cv2.resize(img[y:b,x:r],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    out,_=ocr(roi,use_cls=False)
    return [dict(text=text.strip(),score=float(sc),box=[[x+a/2,y+c/2] for a,c in box]) for box,text,sc in out or [] if text.strip()]

def main():
    cv2.setNumThreads(1)
    d=BASE/'results/a892dad98c2b24d8'
    src=ro(d/'checkpoint.sqlite');frames=ro(BASE/'results/frames-5819c8256d00c154.sqlite')
    qs={q['question_id']:q['question'] for q in read(V/'vendor/AKS/datasets/videomme/videomme.json')}
    tok=Tokenizer.from_file(str(V/'mage_vl/models/tokenizer.json'))
    ocr=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    out=HERE/'results'/hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12];out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(out/'audit.sqlite')
    db.execute('create table if not exists audit(id text primary key,data text)')
    rows=[json.loads(s) for s, in src.execute('select data from inputs')]
    assert len(rows)==39
    for row in tqdm(rows,desc='CPU block and crop audit'):
        k=row['id'];vid=row['video'];q=qs[k]
        if db.execute('select 1 from audit where id=?',(k,)).fetchone():continue
        cap=cv2.VideoCapture(str(V/'datasets/VideoMME/video'/(vid+'.mp4')))
        try:
            old=[];extended=[];crops={}
            for f in sorted(set(row['frames'])):
                ls=json.loads(frames.execute('select data from frames where id=?',(f'{vid}:{f}',)).fetchone()[0]);old.append((f,ls))
                more=crop_read(cap,f,ls,q,ocr);crops[f]=more
                # Keep alternative OCR readings as distinct blocks; avoid double-counting overlapping boxes.
                extended.append((f,ls))
                if more:extended.append((f,more))
            fps=cap.get(cv2.CAP_PROP_FPS)
            result=dict(old=row['text'],group=select(old,q,fps,tok),crop=select(extended,q,fps,tok),new_lines=crops)
            with db:db.execute('insert into audit values(?,?)',(k,json.dumps(result,ensure_ascii=False)))
        finally:cap.release()
    print(out)
if __name__=='__main__':main()
