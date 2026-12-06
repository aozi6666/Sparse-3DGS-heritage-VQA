"""Paired text-stage microbenchmark on every nonempty OCR prompt, with frozen vision answers."""
import fcntl,json,sqlite3,sys
from contextlib import closing
from time import perf_counter
from common import HERE,V,SOURCE,refs,read,sha,atomic
from policy import adopt
sys.path.insert(0,str(V/'videomme_full'))
import protocol as p
from engine import Engine,add_screen_text
import torch
from tqdm import tqdm

def main():
    arms=refs();qs={q['question_id']:q for q in read(p.LABELS)}
    ids=sorted(i for i,r in arms['fixed20_ocr'].items() if r['ocr_text'])
    assert len(ids)==686
    env=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda)
    key=p.signature([sha(HERE/'text_bench.py'),sha(HERE/'policy.py'),sha(SOURCE/'protocol.json'),env,
        [(i,arms['question_only'][i]['prompt_hash'],arms['ocr_only'][i]['prompt_hash'],arms['fixed20'][i]['pred'],arms['fixed20_ocr'][i]['pred']) for i in ids]])[:16]
    out=HERE/'text_results'/key;out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with closing(sqlite3.connect(out/'timing.sqlite')) as db:
        db.execute('create table if not exists pairs(id text primary key,data text)')
        done={i for i, in db.execute('select id from pairs')}
        if len(done)<len(ids):
            e=Engine(True)
            def pair(i,warm=False):
                q=qs[i];base=arms['fixed20'][i]['pred'];vo=arms['fixed20_ocr'][i]
                plain=p.subtitle_prompt(dict(question=q['question'],bodies=[s[2:] for s in q['options']]),'')
                full=add_screen_text(plain,vo['ocr_text'])
                assert p.signature(full)==arms['ocr_only'][i]['prompt_hash'] and p.signature(plain)==arms['question_only'][i]['prompt_hash']
                values={}
                for mode in (('eager','lazy') if int(p.signature(i),16)%2 else ('lazy','eager')):
                    calls=[]
                    def ask(text):
                        result=e.text_answer(text);calls.append(result['pred']);return result['pred']
                    t=perf_counter()
                    if mode=='lazy':
                        answer,_=adopt(base,True,lambda:vo['pred'],lambda:ask(full),lambda:ask(plain))
                    else:
                        a,b=ask(full),ask(plain)
                        answer,_=adopt(base,True,lambda:vo['pred'],lambda:a,lambda:b)
                    values[mode]=dict(seconds=perf_counter()-t,calls=calls,pred=answer)
                return values
            pair(ids[0],True)
            for i in tqdm([i for i in ids if i not in done],initial=len(done),total=len(ids),desc='Paired text timing',unit='q'):
                values=pair(i)
                with db:db.execute('insert into pairs values(?,?)',(i,json.dumps(values)))
        values={i:json.loads(s) for i,s in db.execute('select id,data from pairs')}
        assert set(values)==set(ids)
        summary={mode:dict(seconds=sum(r[mode]['seconds'] for r in values.values()),calls=sum(len(r[mode]['calls']) for r in values.values())) for mode in ('eager','lazy')}
        summary['different_live_answers']=[i for i,r in values.items() if r['lazy']['pred']!=r['eager']['pred']]
        summary['scope']='text stage; 686 nonempty questions, identical frozen visual answers; 2014 empty skipped in both.'
        atomic(out/'summary.json',summary);print(out,summary)
if __name__=='__main__':main()
