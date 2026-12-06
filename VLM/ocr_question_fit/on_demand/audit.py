"""Validate all predictions and actual calls; record separate measured historic stage costs."""
from collections import Counter,defaultdict
import hashlib,math,random
from common import *
from policy import adopt
def main():
    arms=refs();calls=Counter();seconds=Counter();videos=Counter();paths=Counter()
    frozen={r['id']:r for r in map(json.loads,FROZEN.read_text().splitlines())}
    assert len(frozen)==2700 and all(d.keys()==frozen.keys() for d in arms.values())
    eager_text_s=0;pair_changes=0
    for i,r in frozen.items():
        base,vo,to,q=(arms[a][i] for a in ARMS)
        assert all(x['subtitle_tokens']==0 for x in (base,vo,to,q))
        assert vo['ocr_text']==to['ocr_text'] and vo['slots']==base['slots'] and vo['frames']==base['frames']
        def get(a):
            row=arms[a][i];calls[a]+=1
            if a in ('ocr_only','question_only'):seconds[a]+=row['question_s']
            return row['pred']
        v=get('fixed20')
        ans,why=adopt(v,bool(vo['ocr_text']),lambda:get('fixed20_ocr'),lambda:get('ocr_only'),lambda:get('question_only'))
        assert ans==r['new']
        paths[why]+=1
        if vo['ocr_text']:
            assert to['origin']=='generated' and q['origin']=='generated'
            eager_text_s+=to['question_s']+q['question_s']
        videos[r['video']]+=int(ans==r['answer'])-int(v==r['answer'])
        pair_changes+=ans!=v
    # Descriptive cluster bootstrap, holding fitted choices fixed.
    import numpy as np
    rng=np.random.default_rng(20261206);arr=np.array(list(videos.values()))
    draws=np.concatenate([rng.choice(arr,size=(500,len(arr))).sum(axis=1) for _ in range(20)])
    ci=(np.percentile(draws,[2.5,97.5])*100/len(frozen)).tolist()
    out=HERE/'audit';out.mkdir(exist_ok=True)
    report=dict(questions=len(frozen),calls=calls,paths=paths,changed=pair_changes,exact_matches=len(frozen),
                delta_pp_cluster_bootstrap_95=ci,historic_lazy_text_seconds=seconds,historic_eager_text_seconds=eager_text_s,
                eager_population='two text forwards per nonempty OCR prompt',policy_sha256=sha(HERE/'policy.py'))
    atomic(out/'full_replay.json',report)
    all_ext=read(V/'vendor/AKS/datasets/longvideobench/include_frame_idx.json')
    # Lock evaluation IDs without using answers. Full eligible four-choice cohort.
    ids=[{'id':x['id'],'video_id':x['video_id'],'path':x['video_path']} for x in all_ext if x['video_id'] not in videos and len(x['candidates'])==4]
    assert len({r['id'] for r in ids})==len(ids)
    atomic(out/'external_cohort.json',dict(dataset='LongVideoBench val, four-choice, excluding shared VideoMME IDs',policy_sha256=report['policy_sha256'],questions=ids))
    print(report,'external questions/videos',len(ids),len({x['video_id'] for x in ids}))
if __name__=='__main__':main()
