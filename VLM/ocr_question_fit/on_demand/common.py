from pathlib import Path
import hashlib,json,sqlite3
from tempfile import NamedTemporaryFile
HERE=Path(__file__).resolve().parent
V=HERE.parents[1]
SOURCE=V/'videomme_full/results/f0f6e4ea90e511f9'
FROZEN=HERE.parent/'results/72dd6eea541882a7/paired.jsonl'
ARMS=('fixed20','fixed20_ocr','ocr_only','question_only')

def read(p):return json.loads(p.read_text())
def atomic(p,obj):
    with NamedTemporaryFile('w',dir=p.parent,delete=False) as f:
        json.dump(obj,f,ensure_ascii=False,indent=2);tmp=Path(f.name)
    tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def refs():
    db=sqlite3.connect((SOURCE/'checkpoint.sqlite').as_uri()+'?mode=ro',uri=True)
    try:return {arm:{i:json.loads(s) for i,s in db.execute('select id,data from qa where arm=?',(arm,))} for arm in ARMS}
    finally:db.close()
