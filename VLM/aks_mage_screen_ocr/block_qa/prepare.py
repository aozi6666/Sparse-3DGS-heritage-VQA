"""Build a label-blind transcript from frozen full-frame and crop OCR observations."""
from collections import Counter
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'cpu_block_audit'))
from audit import regions, blocktext, rank, valid, ro
from tokenizers import Tokenizer
from tqdm import tqdm

def words(text):
    return frozenset(re.findall(r'[^\W_]+', text.casefold()))

def select(frames, question, fps, tokenizer):
    seen_at = {}
    candidates = []
    for frame, readings in frames.items():
        for lines in readings:
            for line in lines:
                if valid(line):
                    seen_at.setdefault(words(line['text']), set()).add(frame)
            for block in regions(lines):
                if block:
                    candidates.append((frame, block))

    def priority(candidate):
        frame, block = candidate
        hits, mixed, size, confidence = rank(block, question)
        # Repeated chrome across frames should yield to new evidence at equal relevance.
        persistent = sum(len(words(line['text'])) >= 2 and not re.search(r'\d', line['text'])
                         and len(seen_at[words(line['text'])]) >= max(3, len(frames) / 2)
                         for line in block) / len(block)
        return hits, -persistent, mixed, size, confidence

    selected = []
    per_frame = Counter()
    keys = []
    seen_text = set()
    for frame, block in sorted(candidates, key=priority, reverse=True):
        text = blocktext(block)
        key = words(text)
        if not key or per_frame[frame] >= 2:
            continue
        # Preserve changes in numbers between frames. Within a frame reject contained
        # fragments and near-identical readings, including OCR variants from the crop.
        ordered = tuple(re.findall(r'[^\W_]+', text.casefold()))
        numbers = tuple(re.findall(r'\d+(?:[.:]\d+)*', text))
        if ordered in seen_text or any(f == frame and nums == numbers and
               (key <= prior or len(key & prior) / len(key | prior) >= .80)
               for f, nums, prior in keys):
            continue
        trial = sorted(selected + [(frame, text)])
        prompt = '\n'.join(f'[{f/fps:.1f}s] {t}' for f, t in trial)
        if len(tokenizer.encode(prompt, add_special_tokens=False).ids) <= 256:
            selected = trial
            keys.append((frame, numbers, key))
            seen_text.add(ordered)
            per_frame[frame] += 1
    return '\n'.join(f'[{f/fps:.1f}s] {t}' for f,t in selected)

def main():
    directory = BASE / 'results'
    inputs = ro(directory / 'a892dad98c2b24d8/checkpoint.sqlite')
    frames = ro(directory / 'frames-5819c8256d00c154.sqlite')
    crops = ro(BASE / 'cpu_block_audit/results/83583fb0656e/audit.sqlite')
    plan = BASE.parent / 'evaluation/results/practical_mage_v1/24_codec_full714_32768_v1'
    rows = {r['index']:r for r in json.loads((plan/'plan.json').read_text())['rows']}
    tok = Tokenizer.from_file(str(BASE.parent/'mage_vl/models/tokenizer.json'))
    prepared = {}
    for idx, raw in tqdm(list(inputs.execute('select id,data from inputs order by id')), desc='CPU OCR inputs'):
        rec = json.loads(raw)
        crop = json.loads(crops.execute('select data from audit where id=?',(rec['id'],)).fetchone()[0])
        vid = rec['video']
        assert crop['old'] == rec['text'] and rows[idx]['video_id'] == vid
        assert set(map(int,crop['new_lines'])) == set(rec['frames'])
        observations = {}
        for f in sorted(set(rec['frames'])):
            data = frames.execute('select data from frames where id=?',(f'{vid}:{f}',)).fetchone()[0]
            observations[f] = [json.loads(data), crop['new_lines'][str(f)]]
        fps = json.loads((plan/'video_records'/f'{vid}.json').read_text())['video']['fps']
        text = select(observations, rows[idx]['question'], fps, tok)
        prepared[idx] = dict(id=rec['id'], video=vid, frames=rec['frames'], text=text,
                             tokens=len(tok.encode(text, add_special_tokens=False).ids))
    assert len(prepared)==39 and all(r['tokens']<=256 for r in prepared.values())
    out = HERE/'results'
    out.mkdir(exist_ok=True)
    import os
    tmp = out/f'inputs.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(prepared, ensure_ascii=False, sort_keys=True))
    tmp.replace(out/'inputs.json')

if __name__ == '__main__':
    main()
