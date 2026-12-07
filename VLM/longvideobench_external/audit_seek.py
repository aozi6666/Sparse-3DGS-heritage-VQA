"""Migrate paired predictions only for videos whose previously read pixels match."""
import collections
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing

import cv2
from tqdm import tqdm
from ordinal_frames import frames_at

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "results/7d615e990a85c8da"
CACHE = ROOT / "results/seek_audit"


def digest(image):
    return hashlib.sha256(image).digest()


def audit(job):
    video, path, qs, stamp = job
    # Bind the cached verdict to the ordered read requests, media and auditor.
    key = hashlib.sha256(json.dumps(job, sort_keys=False).encode()).hexdigest()
    saved = CACHE / (key + ".json")
    if saved.exists():
        return json.loads(saved.read_text())
    seen = set()
    requests = []
    for layout in qs:
        requests.extend(layout)  # render(), in slot insertion order
        for frame in layout:  # observe() reads a frame only on its first cache miss
            if frame not in seen:
                requests.append(frame)
                seen.add(frame)
    exact = {i: digest(img) for i, img in frames_at(path, seen)}
    cap = cv2.VideoCapture(path)
    differences = set()
    try:
        for i in requests:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if (
                not ok
                or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - i - 1) > 1
                or digest(img) != exact[i]
            ):
                differences.add(i)
    finally:
        cap.release()
    result = dict(
        video=video,
        questions=len(qs),
        checked=len(seen),
        mismatches=sorted(differences),
    )
    tmp = saved.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(saved)
    return result


def migrate():
    manifest = json.loads((OLD / "manifest.json").read_text())
    sources = manifest["sources"]
    old_hash = "e6a0e87943113000d21e03ab5dc7281e077dee7c0b0b62424c1012fdb45a5d9a"
    assert sources["longvideobench_external/runner.py"] == old_hash
    base_sig = lambda m: hashlib.sha256(
        json.dumps(m, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    assert base_sig(manifest) == OLD.name
    for name in ("runner.py", "ordinal_frames.py", "audit_seek.py"):
        sources["longvideobench_external/" + name] = hashlib.sha256(
            (ROOT / name).read_bytes()
        ).hexdigest()
    dest = OLD.parent / base_sig(manifest)
    CACHE.mkdir(exist_ok=True)
    with closing(
        sqlite3.connect((OLD / "checkpoint.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        records = collections.defaultdict(list)
        for (s,) in db.execute("select data from qa order by rowid"):
            r = json.loads(s)
            records[r["video"]].append(list(r["layout"].values()))
        jobs = []
        for vid, qs in records.items():
            m = manifest["media"][vid]
            st = Path(m["path"]).stat()
            assert (st.st_size, st.st_mtime_ns) == (m["bytes"], m["mtime_ns"])
            jobs.append(
                (
                    vid,
                    m["path"],
                    qs,
                    [
                        st.st_size,
                        st.st_mtime_ns,
                        sources["longvideobench_external/audit_seek.py"],
                        sources["longvideobench_external/ordinal_frames.py"],
                    ],
                )
            )
        with ProcessPoolExecutor(max_workers=4) as pool:
            results = list(
                tqdm(
                    pool.map(audit, jobs),
                    total=len(jobs),
                    desc="Audit historical videos",
                )
            )
        bad = {r["video"] for r in results if r["mismatches"]}
        dest.mkdir(exist_ok=True)
        if not (dest / "checkpoint.sqlite").exists():
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
                tmp = Path(f.name)
            with closing(sqlite3.connect(tmp)) as new:
                db.backup(new)
                with new:
                    new.executemany(
                        "delete from frames where video=?", [(v,) for v in bad]
                    )
                    for i, s in new.execute("select id,data from qa").fetchall():
                        if json.loads(s)["video"] in bad:
                            new.execute("delete from qa where id=?", (i,))
            tmp.replace(dest / "checkpoint.sqlite")
        (dest / "seek_audit.json").write_text(
            json.dumps(dict(parent=OLD.name, videos=results), indent=2)
        )
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(
            dest,
            "retained",
            sum(r["questions"] for r in results if not r["mismatches"]),
            "redo videos",
            sorted(bad),
            flush=True,
        )


if __name__ == "__main__":
    migrate()
