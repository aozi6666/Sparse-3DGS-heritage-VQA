import fcntl
import hashlib
import json
import sqlite3
from pathlib import Path
from tqdm import tqdm
from gate import decide

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'full_qa/results/2ad5ff465310334a'
PLAN=HERE.parent.parent/'evaluation/results/practical_mage_v1/24_codec_full714_32768_v1'
def read(p):
    return json.loads(p.read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(p)
def metrics(rows):
    def correct(key):
        return sum(r[key]==r['gt'] for r in rows)
    return dict(n=len(rows),base=correct('baseline'),always=correct('pred'),gate=correct('routed'),
                kept=sum(r['keep'] for r in rows),
                rescued=sum(not r['keep'] and r['pred']!=r['gt']==r['baseline'] for r in rows),
                lost=sum(not r['keep'] and r['baseline']!=r['gt']==r['pred'] for r in rows))
def main():
    protocol=read(SOURCE/'protocol.json')
    plan=read(PLAN/'plan.json')['rows']
    db=sqlite3.connect((SOURCE/'checkpoint.sqlite').as_uri()+'?mode=ro',uri=True)
    inputs={i:json.loads(s) for i,s in db.execute('select id,data from inputs')}
    assert len(inputs)==len(plan)==714
    preds={r['id']:r for r in read(SOURCE/'predictions.json')}
    assert len(preds)==714
    durations={}
    decisions=[]
    for r in tqdm(plan,desc='CPU replay',unit='q'):
        idx=r['index']
        inp=inputs[idx]
        vid=r['video_id']
        if vid not in durations:
            record=read(PLAN/'video_records'/f'{vid}.json')['video']
            durations[vid]=record['total_frames']/record['fps']
        keep,reason=decide(r['question'],inp['text'],durations[vid])
        old=preds[inp['id']]
        assert old['video']==inp['video']==vid
        decisions.append(dict(index=idx,id=inp['id'],video=vid,keep=keep,reason=reason,
                              routed=old['pred'] if keep else old['baseline'],
                              gt=old['gt'],baseline=old['baseline'],pred=old['pred']))
    held=set(protocol['heldout'])
    primary=[r for r in decisions if r['index'] in held]
    assert len(primary)==609 and not {r['video'] for r in primary}&set(protocol['development_videos'])
    summary={'retrospective_609':metrics(primary),'all_714':metrics(decisions)}
    assert (summary['all_714']['base'],summary['all_714']['always'])==(536,539)
    assert (summary['retrospective_609']['base'],summary['retrospective_609']['always'])==(456,457)
    for s in summary.values():
        assert s['gate']==s['always']+s['rescued']-s['lost']
    files=[HERE/'gate.py',Path(__file__),SOURCE/'protocol.json',SOURCE/'predictions.json',PLAN/'plan.json']
    manifest={p.name:digest(p) for p in files}
    manifest['routing_inputs']=hashlib.sha256(json.dumps([inputs,durations],sort_keys=True).encode()).hexdigest()
    out=HERE/'results'/hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        save(out/'manifest.json',manifest)
        save(out/'decisions.json',decisions)
        save(out/'summary.json',summary)
    print(out,summary)
if __name__=='__main__':
    main()
