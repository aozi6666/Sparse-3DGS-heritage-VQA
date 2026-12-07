"""LongVideoBench external validation. Fixed four-way cohort; no external subtitles."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
from time import perf_counter

import cv2
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
V = HERE.parent
LIVE = V / "ocr_question_fit/on_demand"
sys.path[:0] = [str(V / "videomme_full"), str(LIVE), str(V / "mage_vl/practical")]
from policy import adopt
from common import atomic, read, sha

DATA = V / "datasets/LongVideoBench"
COHORT = LIVE / "audit/external_cohort.json"
AKS = V / "vendor/AKS"
LABEL = AKS / "datasets/longvideobench/include_frame_idx.json"
SCORES = AKS / "outscores/longvideobench/blip"
PICKS = AKS / "selected_frames/longvideobench/blip/longvideobench_32.json"
METHODS = ("codec", "fusion", "direct_ocr", "agreement", "adopt")


def prepare():
    cohort = read(COHORT)
    assert sha(LIVE / "policy.py") == cohort["policy_sha256"]
    selected = {x["id"]: x for x in cohort["questions"]}
    files = {x["path"]: x for x in read(DATA / "manifest.json")["files"]}
    assert (
        len(selected) == 349
        and len(files) == 245
        and set(files) == {"videos/" + x["path"] for x in selected.values()}
    )
    rows, frames, scores, picks = map(
        read, (LABEL, SCORES / "frames.json", SCORES / "scores.json", PICKS)
    )
    assert len(rows) == len(frames) == len(scores) == len(picks) == 1337
    groups = defaultdict(list)
    media = {}
    answers = {}
    for r, ids, values, chosen in zip(rows, frames, scores, picks, strict=True):
        i = r["id"]
        if i not in selected:
            continue
        vid = r["video_id"]
        rel = "videos/" + r["video_path"]
        path = DATA / rel
        assert selected[i]["video_id"] == vid and selected[i]["path"] == r["video_path"]
        assert len(r["candidates"]) == 4 and r["correct_choice"] in range(4)
        if vid not in media:
            cap = cv2.VideoCapture(str(path))
            try:
                assert cap.isOpened(), path
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
            finally:
                cap.release()
            assert n > 0 and fps > 0 and path.stat().st_size == files[rel]["size"], path
            media[vid] = dict(
                path=str(path),
                count=n,
                fps=fps,
                bytes=path.stat().st_size,
                mtime_ns=path.stat().st_mtime_ns,
            )
        m = media[vid]
        n = m["count"]
        fps = m["fps"]
        assert abs(n / fps - r["duration"]) < 0.25, (i, n / fps, r["duration"])
        step = ids[1] - ids[0]
        assert abs(step - fps) <= 1.1 and ids == list(
            range(0, len(ids) * step, step)
        ), i
        assert ids[-1] < n and abs(n - len(ids) * step) <= 2 * step, (
            i,
            n,
            len(ids),
            step,
        )
        lookup = dict(zip(ids, values, strict=True))
        assert (
            all(math.isfinite(v) for v in values)
            and 0 < len(set(chosen)) <= 32
            and set(chosen) <= lookup.keys()
        ), i
        ranked = [[] for _ in range(4)]
        for f in sorted(set(chosen)):
            ranked[4 * f // n].append([f, lookup[f]])
        for quarter in ranked:
            quarter.sort(key=lambda pair: -pair[1])
        groups[vid].append(
            dict(id=i, question=r["question"], bodies=r["candidates"], ranked=ranked)
        )
        answers[i] = "ABCD"[r["correct_choice"]]
    assert answers.keys() == selected.keys() and len(media) == 245
    return groups, media, answers


def run_question(engine, video, native, q, smoke):
    from engine import render, add_screen_text
    import protocol as p

    start = perf_counter()
    prompt = p.subtitle_prompt(q, "")
    layout = p.layouts(native, q, 20)
    assert len(layout) <= 20
    payload = render(native, video.reader(), layout) if layout else native
    text, blocks = video.evidence(q, layout)
    assert len(engine.proc.tokenizer.encode(text, add_special_tokens=False)) <= 256
    full = add_screen_text(prompt, text)
    models = {}

    def evaluate(name, fn):
        result = fn()
        models[name] = result
        return result.get("pred")

    def vision(x, s):
        return engine.answer(video.path, x, video.cfg, s, 0)

    codec = evaluate("codec", lambda: vision(native, prompt))
    fusion = evaluate("fusion", lambda: vision(payload, prompt)) if layout else codec
    direct = evaluate("direct_ocr", lambda: vision(payload, full)) if text else fusion
    if text:
        assert (
            models["direct_ocr"]["visual_tokens"]
            == models.get("fusion", models["codec"])["visual_tokens"]
        )
    if smoke:
        # Exercise both text preprocessors even when a real answer would short-circuit.
        for s in (prompt, full):
            assert engine.text_answer(s)["visual_tokens"] == 0
        pred = reason = weak = None
    else:
        pred, reason = adopt(
            fusion,
            bool(text),
            lambda: direct,
            lambda: evaluate("ocr_only", lambda: engine.text_answer(full)),
            lambda: evaluate("question_only", lambda: engine.text_answer(prompt)),
        )
        # At a valid visual disagreement the frozen rule has already queried OCR-only.
        weak = direct if reason in ("adopt", "no_text_change") else fusion
    return dict(
        id=q["id"],
        video=video.vid,
        pred=dict(
            codec=codec, fusion=fusion, direct_ocr=direct, agreement=weak, adopt=pred
        ),
        reason=reason,
        layout=layout,
        blocks=blocks,
        ocr_text=text,
        models=models,
        canvas_count=len(native["images"]),
        seconds=perf_counter() - start,
    )


def report(out, db, answers):
    rs = [json.loads(s) for s, in db.execute("select data from qa order by id")]
    assert {r["id"] for r in rs} == answers.keys()
    scores = {}
    for arm in METHODS:
        base = "codec" if arm in ("codec", "fusion") else "fusion"
        correct = gains = losses = invalid = 0
        for r in rs:
            truth = answers[r["id"]]
            y = r["pred"][arm]
            b = r["pred"][base]
            correct += y == truth
            invalid += y not in ("A", "B", "C", "D")
            gains += y == truth and b != truth
            losses += y != truth and b == truth
        scores[arm] = dict(
            n=len(rs),
            correct=correct,
            accuracy_pct=100 * correct / len(rs),
            against=base,
            gains=gains,
            losses=losses,
            unparsed=invalid,
        )
    atomic(
        out / "predictions.json",
        [
            dict(
                id=r["id"],
                video=r["video"],
                answer=answers[r["id"]],
                pred=r["pred"],
                reason=r["reason"],
            )
            for r in rs
        ],
    )
    import numpy as np

    contrasts = {}
    for arm, ref in [
        ("fusion", "codec"),
        ("adopt", "fusion"),
        ("adopt", "codec"),
        ("adopt", "direct_ocr"),
    ]:
        by_video = defaultdict(lambda: [0, 0])
        gains = losses = 0
        for r in rs:
            truth = answers[r["id"]]
            delta = int(r["pred"][arm] == truth) - int(r["pred"][ref] == truth)
            by_video[r["video"]][0] += delta
            by_video[r["video"]][1] += 1
            gains += delta > 0
            losses += delta < 0
        counts = np.array(list(by_video.values()))
        rng = np.random.default_rng(2026)
        sample = counts[rng.integers(len(counts), size=(5000, len(counts)))].sum(axis=1)
        interval = np.percentile(100 * sample[:, 0] / sample[:, 1], [2.5, 97.5])
        contrasts[f"{arm}_vs_{ref}"] = dict(
            delta_pp=100 * (gains - losses) / len(rs),
            gains=gains,
            losses=losses,
            video_bootstrap_95_pp=interval.tolist(),
        )
    atomic(
        out / "paired.json",
        dict(contrasts=contrasts, decision_paths=Counter(r["reason"] for r in rs)),
    )
    atomic(out / "summary.json", scores)
    print(json.dumps(scores, indent=2), flush=True)


def main(mode):
    groups, media, answers = prepare()
    print("Aligned", len(media), "videos and", len(answers), "questions", flush=True)
    if mode == "check":
        from practical_common import prompt

        for vid, qs in groups.items():
            for q in qs:
                assert q["question"] in prompt(q, 0) and any(q["ranked"])
        sample = sorted(media, key=lambda key: media[key]["count"])
        for vid in (sample[0], sample[len(sample) // 2], sample[-1]):
            frame = next(row[0][0] for row in groups[vid][0]["ranked"] if row)
            cap = cv2.VideoCapture(media[vid]["path"])
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = cap.read()
                assert ok and image.size, (vid, frame)
            finally:
                cap.release()
        print(
            "Verified cohort, AKS positions, four-choice prompts and three sample frame reads."
        )
        return
    import torch
    import protocol as p
    from engine import Engine, Video

    dep = [
        Path(__file__),
        HERE / "run.sh",
        HERE / "ordinal_frames.py",
        HERE / "audit_seek.py",
        COHORT,
        DATA / "manifest.json",
        LABEL,
        PICKS,
        SCORES / "frames.json",
        SCORES / "scores.json",
        LIVE / "policy.py",
        V / "videomme_full/engine.py",
        V / "videomme_full/protocol.py",
        V / "aks_mage_budget_final/render.py",
        V / "aks_mage_budget_final/sampling.py",
        V / "mage_vl/practical/practical_common.py",
        V / "mage_vl/practical/subtitle_common.py",
        p.OCR / "grounded_blocks/blocks.py",
        p.OCR / "experiment.py",
    ]
    dep.extend(
        sorted(p.MODEL.glob("*.py"))
        + sorted(p.MODEL.glob("*.json"))
        + sorted(p.MODEL.glob("*.jinja"))
    )
    dep.extend(sorted((p.OCR / "runtime/rapidocr_onnxruntime").glob("models/*.onnx")))
    manifest = dict(
        cohort="LongVideoBench val, frozen four-choice subset, no external SRT",
        sources={str(f.relative_to(V)): sha(f) for f in dep},
        media=media,
        weights={
            f.name: [f.stat().st_size, f.stat().st_mtime_ns]
            for f in p.MODEL.glob("*.safetensors")
        },
    )
    if mode == "smoke":
        vids = sorted(media, key=lambda v: media[v]["count"])
        # Also cover a nontrivial layout and an OCR-positive prompt if available.
        sample = [
            vids[0],
            min(vids, key=lambda v: abs(media[v]["count"] / media[v]["fps"] - 90)),
        ]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for qa")
        manifest["runtime"] = dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
        )
        sample = list(groups)
    out = HERE / "results" / p.signature(manifest)[:16]
    if mode == "qa":
        out.mkdir(parents=True, exist_ok=True)
        atomic(out / "manifest.json", manifest)
    with closing(
        sqlite3.connect(out / "checkpoint.sqlite" if mode == "qa" else ":memory:")
    ) as db:
        db.execute(
            "create table if not exists qa(id text primary key,data text not null)"
        )
        db.execute(
            "create table if not exists frames(video text, frame integer, data text not null, primary key(video,frame))"
        )
        done = {i for i, in db.execute("select id from qa")}
        assert done <= answers.keys()
        engine = None
        with tqdm(
            total=sum(len(groups[v]) for v in sample),
            initial=len(done),
            desc=mode,
            unit="q",
        ) as bar:
            for vid in sample:
                qs = [q for q in groups[vid] if q["id"] not in done]
                if not qs:
                    continue
                if engine is None:
                    engine = Engine(mode == "qa")
                with tempfile.TemporaryDirectory(dir=HERE / "scratch") as tmp:
                    video = Video(engine, vid, media[vid], Path(tmp), db)
                    video.path = Path(media[vid]["path"])
                    try:
                        native = video.source(0)
                        from ordinal_frames import OrdinalReader

                        wanted = {
                            f for q in qs for f in p.layouts(native, q, 20).values()
                        }
                        video.cap = OrdinalReader(video.path, wanted, Path(tmp))
                        for q in qs:
                            record = run_question(
                                engine, video, native, q, mode == "smoke"
                            )
                            if mode == "qa":
                                with db:
                                    db.execute(
                                        "insert into qa values(?,?)",
                                        (
                                            q["id"],
                                            json.dumps(record, ensure_ascii=False),
                                        ),
                                    )
                            else:
                                print(
                                    "CPU inputs",
                                    q["id"],
                                    record["canvas_count"],
                                    len(record["layout"]),
                                    len(record["blocks"]),
                                    flush=True,
                                )
                            bar.set_postfix_str(q["id"])
                            bar.update()
                    finally:
                        video.close()
        if mode == "qa":
            report(out, db, answers)
            print("Verified complete:", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", nargs="?", default="qa", choices=("qa", "check", "smoke")
    )
    main(parser.parse_args().mode)
