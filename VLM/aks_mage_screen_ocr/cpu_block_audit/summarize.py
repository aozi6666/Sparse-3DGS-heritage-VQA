"""Descriptive diagnostics only. Accuracy requires offline QA."""
from pathlib import Path
import json, sqlite3,re,statistics
from tokenizers import Tokenizer
here=Path(__file__).resolve().parent
base=here.parent
v=base.parent
path=next((here/'results').glob('*/audit.sqlite'))
db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
answers={r['id']:r for r in json.loads((base/'results/a892dad98c2b24d8/predictions.json').read_text())}
qs={x['question_id']:x for x in json.loads((v/'vendor/AKS/datasets/videomme/videomme.json').read_text())}
tok=Tokenizer.from_file(str(v/'mage_vl/models/tokenizer.json'))
def body(t):return re.sub(r'\[\d+(?:\.\d+)?s\]','',t)
def words(t):return set(re.findall(r'\w+',body(t).casefold()))
rows=[]
for k,s in db.execute('select * from audit order by id'):
    r=json.loads(s);a=answers[k]
    row=dict(id=k,question=qs[k]['question'],baseline_correct=a['baseline']==a['gt'])
    o=words(r['old'])
    for arm in ('old','group','crop'):
        text=r[arm];row[arm]=text
        row[arm+'_tokens']=len(tok.encode(text,add_special_tokens=False).ids)
        assert row[arm+'_tokens']<=256
    row['old_unique_word_retention']=len(o & words(r['crop']))/len(o) if o else None
    row['crop_reads']=sum(map(len,r['new_lines'].values()))
    rows.append(row)
assert len(rows)==39 and sum(r['baseline_correct'] for r in rows)==30
stats={}
for label,g in [('all',rows),('originally_correct',[r for r in rows if r['baseline_correct']]),('originally_wrong',[r for r in rows if not r['baseline_correct']])]:
    stats[label]=dict(n=len(g),crop_changes_group=sum(r['crop']!=r['group'] for r in g),original_text_changed=sum(r['crop']!=r['old'] for r in g),median_original_word_retention=statistics.median([r['old_unique_word_retention'] for r in g if r['old_unique_word_retention'] is not None]),median_tokens={a:statistics.median([r[a+'_tokens'] for r in g]) for a in ('old','group','crop')})
for name,obj in [('comparison',rows),('summary',stats)]:
    tmp=path.parent/(name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path.parent/(name+'.json'))
print(json.dumps(stats,indent=2))
