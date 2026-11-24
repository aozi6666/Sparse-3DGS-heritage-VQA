"""Experiment 4. Synchronized offline latency with precomputed AKS scores."""
import argparse, collections, csv, fcntl, hashlib, importlib, itertools, json, os, platform, random, sqlite3, sys, tempfile
from pathlib import Path
from time import perf_counter as clock
import cv2
import numpy as np
from tqdm import tqdm
from unittest.mock import patch
from selection import plan
from timed_render import render

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"aks_mage"
FINAL=HERE.parent/"aks_mage_budget_final"
SEED=20261123
ARMS=("codec","fixed20","short4_else20")

ALL = ARMS + ("rgb32","rgb64")

def read(path):
    return json.loads(path.read_text())

def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)

def select():
    groups=collections.defaultdict(dict)
    for q in read(OLD/"questions.json"):
        groups[q["duration"]].setdefault(q["video"],[]).append(q)
    rng=random.Random(SEED)
    selected=[]
    orders=list(itertools.permutations(ARMS))
    for duration in ("short","medium","long"):
        g=groups[duration]
        vids=rng.sample(sorted(g),12)
        for i,vid in enumerate(vids):
            assert len(g[vid])==3
            selected.append((vid,g[vid],orders[i%6]))
    rng.shuffle(selected)
    return selected

def summary(db,out):
    data=[json.loads(s) for s, in db.execute("SELECT record FROM videos ORDER BY video,arm")]
    assert len(data)==180
    write(out/"video_records.json",data)
    rows=[]
    for arm,d in itertools.product(ALL,("short","medium","long","balanced_all")):
        videos=[v for v in data if v["arm"]==arm and (d=="balanced_all" or v["duration"]==d)]
        qs=[q for v in videos for q in v["questions"]]
        a=np.array([q["question_s"] for q in qs])
        row=dict(arm=arm,duration=d,videos=len(videos),questions=len(qs),
                 mean_video_three_q_s=np.mean([v["video_total_s"] for v in videos]),
                 p50_question_s=np.median(a),p90_question_s=np.percentile(a,90),
                 mean_codec_s=np.mean([v["codec_s"] for v in videos]))
        for field in ("tokens","replaced","lookup_s","plan_s","rgb_decode_s","rebuild_s","processor_transfer_s","generate_s","output_tokens"):
            row["mean_"+field]=np.mean([q[field] for q in qs])
        row.update(accuracy=sum(q["correct"] for q in qs)/len(qs),
                   mean_shared_rgb_s=np.mean([v["shared_rgb_s"] for v in videos]),
                   amortized_question_s=row["mean_video_three_q_s"]/3)
        rows.append(row)
    tmp=out/"summary.tmp"
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(out/"summary.csv")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    selected=select()
    original=read(HERE.parent/"aks_mage_timing/results/2e596ff212820ce3/protocol.json")
    assert [(v,[q['id'] for q in g]) for v,g,_ in selected]==[(r['video'],r['ids']) for r in original['videos']]
    selected=[(v,g,random.Random(f"{SEED}:{v}").sample(ALL,len(ALL))) for v,g,_ in selected]
    csv_path=FINAL/"candidates.json"
    historical=OLD/"runs/cd294b5855bcae9c.jsonl"
    deps=[historical,Path(__file__),HERE/"selection.py",HERE/"timed_render.py",HERE/"run.sh",OLD/"evaluate.py",OLD/"questions.json",csv_path]
    h=hashlib.sha256()
    for p in deps:h.update(p.read_bytes())
    out=HERE/"results"/h.hexdigest()[:16];out.mkdir(parents=True,exist_ok=True)
    lock=(out/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(out/"checkpoint.sqlite")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS videos(video TEXT,arm TEXT,record TEXT,PRIMARY KEY(video,arm))")
    done=set(db.execute("SELECT video,arm FROM videos"))
    write(out/"protocol.json",dict(seed=SEED,selection="12 videos per length; three original questions per video",
          timing="Precomputed BLIP rankings. Native codec or uniform RGB decode/resize charged once per video per arm. Question latency excludes shared codec and video-open costs. Three-question total includes both. GPU synchronized. No cross-arm prediction reuse.",
          videos=[dict(video=v,duration=g[0]["duration"],ids=[q["id"] for q in g],order=o) for v,g,o in selected]))
    print(out, len(done),"/180",flush=True)
    if args.prepare:return
    if len(done)==180:
        summary(db,out);return
    sys.path.insert(0,str(OLD))
    import evaluate as base
    torch=base.torch
    if not torch.cuda.is_available():raise SystemExit("GPU required")
    sync=torch.cuda.synchronize
    gpu=torch.cuda.get_device_name()
    import transformers
    env=dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,transformers=transformers.__version__,opencv=cv2.__version__,python=platform.python_version())
    envfile=out/"environment.json"
    if envfile.exists() and read(envfile)!=env:raise RuntimeError("GPU or software changed; use a matching environment for comparable timing.")
    write(envfile,env)
    t=clock();ranks=read(csv_path);load_s=clock()-t
    used4={r["id"]:r["anchors"] for r in map(json.loads,historical.read_text().splitlines())}
    proc=base.AutoProcessor.from_pretrained(base.MODEL,trust_remote_code=True,local_files_only=True)
    codec=importlib.import_module(".codec_video_processing_mage_vl",type(proc).__module__.rsplit(".",1)[0])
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

    def question(q,arm,native,cap,video,cfg):
        sync();start=clock()
        k=0 if arm=="codec" or arm.startswith("rgb") else (4 if arm=="short4_else20" and q["duration"]=="short" else 20)
        lookup=planning=decode=rebuild=0.;layout={};payload=native
        if k:
            t=clock();rank=ranks[q["id"]];lookup=clock()-t
            t=clock();layout=plan(native,rank,used4[q["id"]],k);planning=clock()-t
            payload,decode,rebuild=render(native,cap,layout)
        t=clock()
        if arm.startswith("rgb"):
            n=int(arm[3:])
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
        else:
            inputs=base.inputs_for(proc,codec,payload,video,q,cfg).to(model.device)
        inputs["pixel_values"]=inputs["pixel_values"].to(model.dtype)
        sync();prep=clock()-t
        t=clock()
        with torch.inference_mode():tokens=model.generate(**inputs,max_new_tokens=256,do_sample=False)
        sync();gen=clock()-t
        response=tokens[0,inputs["input_ids"].shape[1]:]
        raw=proc.tokenizer.decode(response,skip_special_tokens=True).strip()
        visual=int((inputs["input_ids"]==proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum().item())
        return dict(id=q["id"],correct=base.letter(raw)==q["answer"],raw=raw,answer=q["answer"],cap=k,tokens=visual,replaced=len(layout),lookup_s=lookup,
                    plan_s=planning,rgb_decode_s=decode,rebuild_s=rebuild,processor_transfer_s=prep,generate_s=gen,
                    output_tokens=len(response),question_s=clock()-start)
    warmed=set()
    with tqdm(total=180,initial=len(done),unit="video-arm") as bar:
        for vid,group,order in selected:
            if all((vid,a) in done for a in order):continue
            video=base.DATA/"video"/(vid+".mp4")
            with tempfile.TemporaryDirectory(dir=out) as td:
                cfg=dict(engine="hevc",target_canvas=32,patch=16,cache_root=Path(td))
                opts={**proc._codec_config_defaults,**cfg,"max_pixels":150000}
                native=None
                for arm in order:
                    if (vid,arm) in done:continue
                    shared_codec=shared_rgb=0.
                    if arm.startswith("rgb"):
                        t=clock();payload=load_rgb(video,int(arm[3:]));shared_rgb=clock()-t
                    else:
                        if native is None:
                            t=clock();native=codec.process_codec_video(str(video),codec.CodecConfig(**opts));codec_s=clock()-t
                            prior=db.execute("SELECT record FROM videos WHERE video=? AND arm IN (?,?,?) LIMIT 1",(vid,*ARMS)).fetchone()
                            if prior:codec_s=json.loads(prior[0])["codec_s"]
                        payload=native;shared_codec=codec_s
                    def open_cap():
                        return cv2.VideoCapture(str(video)) if arm in ARMS[1:] else None
                    if arm not in warmed:
                        cap=open_cap()
                        try:question(group[0],arm,payload,cap,video,cfg)
                        finally:
                            if cap is not None:cap.release()
                        warmed.add(arm)
                    sync();start=clock();cap=open_cap()
                    try:qs=[question(q,arm,payload,cap,video,cfg) for q in group]
                    finally:
                        if cap is not None:cap.release()
                    total=shared_codec+shared_rgb+clock()-start
                    rec=dict(video=vid,arm=arm,duration=group[0]["duration"],questions=qs,codec_s=shared_codec,
                             shared_rgb_s=shared_rgb,video_total_s=total,
                             source_frame_ids=payload[1].tolist() if arm.startswith("rgb") else None)
                    with db:db.execute("INSERT INTO videos VALUES(?,?,?)",(vid,arm,json.dumps(rec)))
                    bar.set_postfix_str(vid+" "+arm);bar.update()
                    del payload
    summary(db,out)
if __name__=="__main__":main()
