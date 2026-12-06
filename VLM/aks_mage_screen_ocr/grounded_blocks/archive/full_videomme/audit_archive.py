"""Rebuild the reported full VideoMME rows from compact predictions. CPU/stdlib."""
import gzip
import json
from collections import Counter
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "ocr_question_fit/on_demand"))
from policy import adopt

def main():
    with gzip.open(HERE / "full_predictions.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len({r["id"] for r in rows}) == 2700
    assert len({r["video"] for r in rows}) == 900
    assert Counter(r["duration"] for r in rows) == dict(short=900, medium=900, long=900)
    for key in ("fixed20", "fixed20_srt"):
        totals = Counter()
        for r in rows:
            ans, _ = adopt(r[key], r["has_ocr"], lambda: r[key+"_ocr"], lambda: r["ocr_only"], lambda: r["question_only"])
            totals[r["duration"]] += ans == r["gt"]
            totals["base"] += r[key] == r["gt"]
            totals["direct"] += r[key+"_ocr"] == r["gt"]
            totals["module"] += ans == r["gt"]
            totals["gain"] += ans == r["gt"] != r[key]
            totals["loss"] += r[key] == r["gt"] != ans
        assert totals["module"] == totals["base"] + totals["gain"] - totals["loss"]
        assert totals["module"] == {"fixed20":1776,"fixed20_srt":1981}[key]
        print(key, dict(totals))

if __name__ == "__main__":
    main()
