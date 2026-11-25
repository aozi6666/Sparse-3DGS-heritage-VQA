"""Experiment 4. Synchronized offline latency with precomputed AKS scores."""
import argparse, collections, csv, fcntl, hashlib, importlib, itertools, json, os, platform, random, sqlite3, sys, tempfile
from pathlib import Path
from time import perf_counter as clock
import cv2
import numpy as np
from tqdm import tqdm
from unittest.mock import patch



HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"aks_mage"
FINAL=HERE.parent/"aks_mage_budget_final"

PRIOR=HERE.parent/"aks_mage_rgb_timing"
SOURCE=PRIOR/"results/53c46dc1fb5f9a5f"
FIXED=FINAL/"results/eab255d8130df5b9/predictions.jsonl"
def read(path):
    return json.loads(path.read_text())

def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    parts=[OLD/"runs/cd294b5855bcae9c.jsonl",PRIOR/"measure.py",PRIOR/"selection.py",PRIOR/"timed_render.py",PRIOR/"run.sh",OLD/"evaluate.py",OLD/"questions.json",FINAL/"candidates.json"]
    h=hashlib.sha256()
    for path in parts:h.update(path.read_bytes())
    assert h.hexdigest()[:16]==SOURCE.name,"Historical experiment inputs changed"
    groups=collections.defaultdict(list)
    for q in read(OLD/"questions.json"):groups[q["video"]].append(q)
    fixed={r["id"]:r for r in map(json.loads,FIXED.read_text().splitlines()) if r["budget"]==20}
    assert len(groups)==238 and all(len(g)==3 for g in groups.values())
    assert set(fixed)=={q["id"] for g in groups.values() for q in g} and sum(r["correct"] for r in fixed.values())==485
    for vid,g in groups.items():
        for q in g:
            r=fixed[q["id"]]
            assert (r["video"],r["answer"],r["duration"])==(vid,q["answer"],q["duration"])
    historical=[v for v in read(SOURCE/"video_records.json") if v["arm"]=="rgb32"]
    assert len({v["video"] for v in historical})==len(historical)==36
    for v in historical:
        assert len(set(v["source_frame_ids"]))==32
        assert [(q["id"],q["answer"]) for q in v["questions"]]==[(q["id"],q["answer"]) for q in groups[v["video"]]]
    out=HERE/"results"/hashlib.sha256(Path(__file__).read_bytes()+FIXED.read_bytes()+(SOURCE/"video_records.json").read_bytes()).hexdigest()[:16]
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(out/"checkpoint.sqlite")
    db.execute("create table if not exists videos(video text primary key,record text)")
    with db:
        for v in historical:
            db.execute("insert or ignore into videos values(?,?)",(v["video"],json.dumps(dict(v,origin="prior108"))))
    done={i for i, in db.execute("select video from videos")}
    print(out,"saved:",3*len(done),"/714",flush=True)
    if args.prepare:return
    if len(done)==238:
        report(db,out,fixed);return
    sys.path.insert(0,str(OLD))
    import evaluate as base
    torch=base.torch
    if not torch.cuda.is_available():raise SystemExit("GPU required")
    sync=torch.cuda.synchronize
    gpu=torch.cuda.get_device_name()
    import transformers
    env=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,transformers=transformers.__version__,opencv=cv2.__version__,python=platform.python_version())
    assert env==read(SOURCE/"environment.json"),"Different timing environment"
    proc=base.AutoProcessor.from_pretrained(base.MODEL,trust_remote_code=True,local_files_only=True)
    model=base.AutoModelForCausalLM.from_pretrained(base.MODEL,trust_remote_code=True,local_files_only=True,torch_dtype="auto",device_map="auto").eval()
    vp=proc.video_processor
    vp.max_pixels=150000
    vp.min_pixels=3136
    frame_module=importlib.import_module(type(vp).__module__)
    def load_rgb(path,n):
        frames=frame_module.extract_video_frames_to_pil(str(path),max_frames=n,fixed_num_frames=n,
                patch_size=vp.patch_size,min_pixels=vp.min_pixels,max_pixels=vp.max_pixels,resize_frames=True)
        assert len(frames[0])==len(set(frames[1].tolist()))==n
        return frames

    def question(q,payload,video):
        sync();start=clock();t=clock();n=32
        prompt=base.PREFIX+"\n\nQuestion: "+q["question"]+"\n"+"\n".join(q["options"])+"\nAnswer:"
        msg=[dict(role="user",content=[dict(type="video"),dict(type="text",text=prompt)])]
        text=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        with patch.object(frame_module,"extract_video_frames_to_pil",return_value=payload) as loader:
            inputs=proc(text=[text],videos=[str(video)],video_backend="frames",num_frames=n,
                        padding=True,return_tensors="pt")
        loader.assert_called_once()
        grid=inputs["image_grid_thw"]
        assert grid[:,0].sum().item()==n and len(grid)==n
        patches=grid.prod(dim=1).sum().item()
        slots=(inputs["input_ids"]==proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum().item()
        assert slots*4==patches==inputs["patch_positions"].shape[0]
        inputs=inputs.to(model.device)
        inputs["pixel_values"]=inputs["pixel_values"].to(model.dtype)
        sync();prep=clock()-t
        t=clock()
        with torch.inference_mode():tokens=model.generate(**inputs,max_new_tokens=256,do_sample=False)
        sync();gen=clock()-t
        response=tokens[0,inputs["input_ids"].shape[1]:]
        raw=proc.tokenizer.decode(response,skip_special_tokens=True).strip()
        visual=int((inputs["input_ids"]==proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum().item())
        return dict(id=q["id"],raw=raw,answer=q["answer"],correct=base.letter(raw)==q["answer"],
                    tokens=visual,output_tokens=len(response),processor_transfer_s=prep,generate_s=gen,question_s=clock()-start)
    warmed=False
    with tqdm(total=714,initial=3*len(done),unit="q") as bar:
        for vid,group in groups.items():
            if vid in done:continue
            video=base.DATA/"video"/(vid+".mp4")
            t=clock();payload=load_rgb(video,32);decode=clock()-t
            if not warmed:
                question(group[0],payload,video);warmed=True
            sync();t=clock()
            qs=[question(q,payload,video) for q in group]
            rec=dict(video=vid,duration=group[0]["duration"],questions=qs,shared_rgb_s=decode,
                     source_frame_ids=payload[1].tolist(),origin="new606",video_total_s=clock()-t+decode)
            with db:db.execute("insert into videos values(?,?)",(vid,json.dumps(rec)))
            del payload
            bar.update(3)
    report(db,out,fixed)

def report(db,out,fixed):
    data=[json.loads(s) for s, in db.execute("select record from videos order by video")]
    assert len(data)==238
    rows=[]
    for duration in ("overall","short","medium","long"):
        vs=[v for v in data if duration=="overall" or v["duration"]==duration]
        qs=[q for v in vs for q in v["questions"]]
        n=len(qs);assert n=={"overall":714,"short":219,"medium":258,"long":237}[duration]
        rgb=sum(q["correct"] for q in qs)
        k=sum(fixed[q["id"]]["correct"] for q in qs)
        total=sum(v["video_total_s"] for v in vs)
        rows.append(dict(duration=duration,n=n,rgb_accuracy=rgb/n,k20_accuracy=k/n,k20_delta_pp=100*(k-rgb)/n,
                         k20_only=sum(fixed[q["id"]]["correct"] and not q["correct"] for q in qs),
                         rgb_only=sum(q["correct"] and not fixed[q["id"]]["correct"] for q in qs),
                         rgb_total_s=total,rgb_amortized_s=total/n,rgb_generate_s=sum(q["generate_s"] for q in qs)/n,
                         rgb_tokens=sum(q["tokens"] for q in qs)/n))
    write(out/"video_records.json",data)
    write(out/"summary.json",rows)
    with (out/"summary.tmp").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/"summary.tmp").replace(out/"summary.csv")
    print(rows,flush=True)
if __name__=="__main__":main()
