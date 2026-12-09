#!/usr/bin/env python
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy==1.26.4", "scikit-learn==1.9.1", "scipy==1.17.1", "pandas==2.3.3", "joblib==1.6.0",
#     "threadpoolctl==3.7.0", "sleap-io==0.9.2", "h5py==3.16.0", "shapely==2.2.0",
#     "matplotlib==3.11.2",  # imported at load time by Tom's pipeline.py (so is xgboost: stubbed below)
# ]
# ///
"""Per-frame behavior syllables, computed exactly the way Tom Han's age predictor computes them.

Tom's project (26-10-individual-age-predictor, on the talmo share) assigns every frame of every HCM
recording to one of 100 k-means syllables, but keeps only per-mouse counts per 10-minute chunk. To map
syllables onto the labeler's behaviors we need the syllable of each labeled frame, so this script
re-runs his pipeline frame by frame, with his own code and his frozen model, both read from the share:

    re-ID identity table + tracked .slp
      -> 26-10-individual-age-predictor/src/extract_completed.py   (his production feature adapter:
         relabel tracks to identities, filter and prune poses, 63 features per frame, cut into
         30000-frame = 10 min chunks; a recording's last partial chunk is dropped)
      -> 26-06-Age-Predictor-Rerun/03_syllables/pipeline_v25.py `_clean_chunk`   (body length = median
         over the chunk, length-normalized features, 54 features)
      -> models/production/representations/08675465319be20a6b78fb44/   (clip, StandardScaler,
         PCA 15, then kmeans_4af6a884e786, K=100)

A frame gets a syllable only when all 54 features are finite, and a mouse gets none in a chunk with
fewer than 1000 such frames; those frames are -1 here, as they are uncounted in Tom's histograms.

Because body length is normalized per 10-minute chunk, a clip's syllables depend on the minutes around
it, so features are always computed on the whole source recording and the clip's frames cut out after.

Nothing on the share is written: his modules are imported with bytecode writing off (no __pycache__),
features go to a local scratch folder, and ROIs come from his frozen rois.json snapshot.

    # one recording, checked chunk by chunk against Tom's own counts
    uv run scripts/tom_syllables.py recording b21_20260609_h04 --check
    # every labeled clip of a project -> <project>/syllables/kmeans_4af6a884e786/<video_id>.npy
    uv run scripts/tom_syllables.py project ~/laras-projects/reid-b21-h04-h16 --workers 4

Checked against Tom's own counts: reid-b21-h04-h16's 85 labeled-clip recordings match exactly in 78; in
the other 7, 1-2 frames out of 200-380k land in another syllable (floating-point near-ties between two
centroids, this Mac vs his Linux server; valid-frame counts identical). b7_20250522_h15 and _h06 (SOD1)
match exactly.

Clip output: int16 (n_frames, n_tracks) in the clip's own frame and track order (the order the labels
use), -1 = no syllable. Each clip's tracks are matched to identities by name (mouse_i) and the match is
checked against the poses themselves; index.json records that check and the recording-level one.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True                       # never leave __pycache__ in Tom's folders
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

TOM_REL = "than/26-10-individual-age-predictor"
PRED_REL = "than/26-06-Age-Predictor-Rerun"
REPRESENTATION = "08675465319be20a6b78fb44"
KMEANS = "kmeans_4af6a884e786"
KMEANS_SHA256 = "59db12ab9adff0ab51c25f129f07cd9afe4454fc5c19e41ba6928af6b993d1f0"
PREPROCESSING_SHA256 = "4d8668dd4dcde5bc4940d96c22af5652d0e2e631aad440474fbaadc13161acf1"
K = 100
CHUNK = 30_000          # frames per chunk: 10 min at 50 fps
MIN_VALID = 1000        # a mouse needs this many valid frames in a chunk to be assigned at all
BLOCK = 4096            # configs/production_model.json inference_block_frames
MIN_COMPARED = 50       # frames where a clip track and its identity both have a pose, to call a match
VAST_PREFIXES = ("/root/vast/", "/mnt/vast/")
HOME = Path.home()
DEFAULT_CACHE = HOME / "tom_syllables" / "frames"
DEFAULT_TOM_COUNTS = HOME / "tom_syllables" / REPRESENTATION / "assignments"
_ROI_KEY = re.compile(r'^  "([0-9a-f-]{36})": ')
_STEM = re.compile(r"^(b\d+_\d{8}_h\d{2})(?![0-9])")
WORKER: dict = {}


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def on_share(path: str, share: Path) -> str:
    for prefix in VAST_PREFIXES:
        if path.startswith(prefix):
            return str(share / path[len(prefix):])
    return path


def source_key(path: str) -> str:
    """<experiment>/<cam>/<session>/<cam>.<hour> for a recording's video, .slp or predictions file."""
    p = Path(path)
    return "/".join([*p.parts[-4:-1], ".".join(p.name.split(".")[:2])])


# ---------------------------------------------------------------------------------------------------
# Tom's records, ROIs and modules
# ---------------------------------------------------------------------------------------------------
def load_records(share: Path) -> list[dict]:
    """Tom's production extraction manifest: every recording he extracted (all batches except 18)."""
    return json.loads((share / TOM_REL / "work/completed_features/manifest.json").read_text())


def tom_status(share: Path, rid: str) -> dict | None:
    p = share / TOM_REL / "work/completed_features/records" / f"{rid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_rois(share: Path, rids: set[str], cache: Path) -> dict[str, dict]:
    """ROIs from Tom's frozen snapshot (rois.json, 754 MB), streamed so only the wanted ones are parsed,
    and kept locally per recording so the big file is read once."""
    d = cache / "rois"
    d.mkdir(parents=True, exist_ok=True)
    out = {r: json.loads((d / f"{r}.json").read_text()) for r in rids if (d / f"{r}.json").exists()}
    missing = rids - set(out)
    if missing:
        print(f"reading {len(missing)} ROI(s) from Tom's rois.json ...", flush=True)
        cur, buf = None, []
        with (share / TOM_REL / "work/completed_features/rois.json").open() as f:
            for line in f:
                m = _ROI_KEY.match(line)
                if m or line.startswith("}"):
                    if cur in missing:
                        out[cur] = json.loads("{" + "".join(buf).rstrip().rstrip(",") + "}")[cur]
                        (d / f"{cur}.json").write_text(json.dumps(out[cur]))
                    cur, buf = (m.group(1) if m else None), []
                if cur in missing:
                    buf.append(line)
    return out


def import_tom(share: Path):
    """Tom's production feature adapter and the frozen cleaning, as his production run used them."""
    try:
        import xgboost  # noqa: F401
    except Exception:
        # pipeline.py imports XGBRegressor at load time but only its age regression (run_batch_out) uses
        # it; on a Mac xgboost also needs OpenMP installed. A placeholder that refuses to be used.
        stub = types.ModuleType("xgboost")

        class XGBRegressor:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("xgboost is a placeholder here: feature extraction never uses it")
        stub.XGBRegressor = XGBRegressor
        sys.modules["xgboost"] = stub
    sys.path.insert(0, str(share / TOM_REL / "src"))
    import extract_completed  # noqa: E402  (his adapter: identity check, ROI gate, extract_worker)
    spec = importlib.util.spec_from_file_location("frozen_syllables",
                                                  share / PRED_REL / "03_syllables/pipeline_v25.py")
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    # pilot_models.py does the same before production: clipping comes from the representation's own
    # limits (preprocessing.joblib), not v2.5's fixed winsorizing.
    frozen.WINSORIZE_LIMITS_V25 = {}
    return extract_completed, frozen


def load_model(share: Path):
    import joblib
    d = share / TOM_REL / "models/production/representations" / REPRESENTATION
    assert sha256(d / "preprocessing.joblib") == PREPROCESSING_SHA256, "Tom's preprocessing changed"
    assert sha256(d / f"{KMEANS}.joblib") == KMEANS_SHA256, "Tom's k-means model changed"
    return joblib.load(d / "preprocessing.joblib"), joblib.load(d / f"{KMEANS}.joblib")


def project_features(x, transform):
    """production_representation.project, verbatim."""
    lo, hi, scaler, pca = transform
    return np.asarray(pca.transform(scaler.transform(np.clip(x, lo, hi))), dtype=np.float64)


# ---------------------------------------------------------------------------------------------------
# one recording
# ---------------------------------------------------------------------------------------------------
def worker_init(share: str):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)                     # as Tom's assignment workers
    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices in his feature code, expected
    share = Path(share)
    adapter, frozen = import_tom(share)
    transform, kmeans = load_model(share)
    WORKER.update(share=share, adapter=adapter, frozen=frozen, transform=transform, kmeans=kmeans)


def recording_syllables(record: dict, roi: dict, cache: str) -> dict:
    """Per-frame syllables for one whole recording, cached as <cache>/<KMEANS>/<recording_id>.npz."""
    cache = Path(cache)
    rid = record["recording_id"]
    target = cache / KMEANS / f"{rid}.npz"
    if target.exists():
        return {"recording_id": rid, "status": "cached", "path": str(target)}
    share, adapter, frozen = WORKER["share"], WORKER["adapter"], WORKER["frozen"]
    r = dict(record, slp_path=on_share(record["slp_path"], share),
             ident_table=on_share(record["ident_table"], share))
    scratch = cache / "_features" / rid
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    t0 = time.monotonic()
    try:
        res = adapter.extract_one((r, roi, str(scratch)))
        if res["status"] not in ("ok", "skipped"):
            return {"recording_id": rid, "status": res["status"], "error": res.get("error")}
        nm, n = int(r["n_mice"]), int(res["n_chunks"])
        syl = np.full((n * CHUNK, nm), -1, dtype=np.int16)
        counts = np.zeros((n, nm, K), dtype=np.int32)
        valid_counts = np.zeros((n, nm), dtype=np.int64)
        roi_missing = np.zeros(n, dtype=bool)
        for c in range(n):
            with np.load(Path(res["feature_directory"]) / f"{rid}_c{c}.npz", allow_pickle=False) as z:
                raw = z["features"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                clean = frozen._clean_chunk(raw.copy())
            if clean is None:
                roi_missing[c] = True
                continue
            assert clean.shape == (CHUNK, nm, 54)
            for m in range(nm):
                valid = np.flatnonzero(np.isfinite(clean[:, m]).all(axis=1))
                valid_counts[c, m] = len(valid)
                if len(valid) < MIN_VALID:
                    continue
                for off in range(0, len(valid), BLOCK):
                    frames = valid[off:off + BLOCK]
                    x = project_features(clean[frames, m], WORKER["transform"])
                    syl[c * CHUNK + frames, m] = WORKER["kmeans"].predict(x)
                counts[c, m] = np.bincount(syl[c * CHUNK + valid, m], minlength=K)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, syllable=syl, counts=counts, valid_counts=valid_counts,
                            roi_missing=roi_missing, n_frames_orig=res.get("n_frames_orig", -1),
                            record=json.dumps(record))
        tmp.replace(target)
        return {"recording_id": rid, "status": "computed", "path": str(target),
                "seconds": round(time.monotonic() - t0, 1)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def check_against_tom(rec_npz: Path, tom_counts: Path) -> dict:
    """Bin the per-frame syllables to Tom's chunks and compare with his own counts."""
    with np.load(rec_npz) as z:
        mine, valid, roi = z["counts"], z["valid_counts"], z["roi_missing"]
    rid = rec_npz.stem
    theirs_path = tom_counts / f"{rid}.npz"
    if not theirs_path.exists():
        return {"checked": False, "why": f"no counts from Tom for {rid}"}
    with np.load(theirs_path) as z:
        theirs, t_valid, t_roi = z[KMEANS], z["valid_counts"], z["roi_missing"]
    if mine.shape != theirs.shape:
        return {"checked": True, "match": False, "why": f"shape {mine.shape} vs Tom's {theirs.shape}"}
    moved = int(np.abs(mine.astype(np.int64) - theirs).sum() // 2)
    return {"checked": True, "match": bool(moved == 0 and np.array_equal(valid, t_valid)
                                           and np.array_equal(roi, t_roi)),
            "valid_frames_equal": bool(np.array_equal(valid, t_valid)),
            "roi_missing_equal": bool(np.array_equal(roi, t_roi)),
            "frames_in_another_syllable": moved, "assigned_frames": int(theirs.sum())}


def run_recordings(records: list[dict], share: Path, cache: Path, workers: int) -> dict[str, dict]:
    rois = load_rois(share, {r["recording_id"] for r in records}, cache)
    todo = [r for r in records if not (cache / KMEANS / f"{r['recording_id']}.npz").exists()]
    out = {r["recording_id"]: {"recording_id": r["recording_id"], "status": "cached"}
           for r in records if r not in todo}
    if not todo:
        return out
    print(f"computing {len(todo)} recording(s) with {workers} worker(s) ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=worker_init, initargs=(str(share),)) as pool:
        futs = {pool.submit(recording_syllables, r, rois.get(r["recording_id"]), str(cache)): r
                for r in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            try:
                res = f.result()
            except Exception as e:                      # one bad recording must not stop the rest
                res = {"recording_id": r["recording_id"], "status": "error",
                       "error": f"{type(e).__name__}: {e}"}
            out[r["recording_id"]] = res
            print(f"  [{i}/{len(todo)}] {r['reid_stem']}: {res['status']}"
                  + (f" ({res['seconds']} s)" if "seconds" in res else "")
                  + (f" -- {res.get('error')}" if res.get("error") else ""), flush=True)
    return out


# ---------------------------------------------------------------------------------------------------
# a labeler project's clips
# ---------------------------------------------------------------------------------------------------
def relabeled_poses(record: dict, share: Path, start: int, end: int) -> np.ndarray:
    """Raw poses of frames [start, end) relabeled to identities, as extract_worker relabels them
    (before any filtering): (frames, n_mice, nodes, 2)."""
    import sleap_io as sio
    tab = np.load(on_share(record["ident_table"], share), allow_pickle=True)
    lane, tab_tracks = tab["lane_ident"], [str(x) for x in tab["tracks"]]
    labels = sio.load_slp(on_share(record["slp_path"], share), open_videos=False, lazy=True)
    src = labels.numpy(return_confidence=False).astype(np.float32)
    col = {t.name: i for i, t in enumerate(labels.tracks)}
    nm = int(record["n_mice"])
    end = min(end, src.shape[0], lane.shape[0])
    out = np.full((end - start, nm, src.shape[2], 2), np.nan, dtype=np.float32)
    for r, name in enumerate(tab_tracks):
        if name not in col:
            continue
        lab = lane[start:end, r]
        for i in range(nm):
            m = np.nonzero(lab == i)[0]
            out[m, i] = src[start + m, col[name]]
    return out


def identity_check(clip_slp: str, record: dict, share: Path, start: int, end: int) -> dict:
    """Does clip track mouse_i carry the same poses as identity i in Tom's relabeled recording?
    agreement[t][i] = share of frames, among those where both have a pose, with identical keypoints."""
    import sleap_io as sio
    clip = sio.load_slp(clip_slp, open_videos=False)
    names = [t.name for t in clip.tracks]
    # Built by track index, not with clip.numpy(): that returns a single untracked column when no frame
    # holds more than one instance (see poseio.py), which would scramble the track order.
    n_frames = max((lf.frame_idx for lf in clip.labeled_frames), default=-1) + 1
    mine = np.full((n_frames, len(names), len(clip.skeletons[0].nodes), 2), np.nan, dtype=np.float32)
    col = {id(t): i for i, t in enumerate(clip.tracks)}
    for lf in clip.labeled_frames:
        for inst in lf.instances:
            if inst.track is not None and id(inst.track) in col:
                mine[lf.frame_idx, col[id(inst.track)]] = inst.numpy()
    ref = relabeled_poses(record, share, start, end)
    n = min(len(mine), len(ref))
    agree = np.zeros((len(names), ref.shape[1]))
    compared = np.zeros((len(names), ref.shape[1]), dtype=int)
    for t in range(len(names)):
        a = mine[:n, t]
        has_a = np.isfinite(a).any(axis=(1, 2))
        for i in range(ref.shape[1]):
            b = ref[:n, i]
            both = has_a & np.isfinite(b).any(axis=(1, 2))
            same = np.all((np.abs(a - b) < 1e-3) | (np.isnan(a) & np.isnan(b)), axis=(1, 2))
            compared[t, i] = both.sum()
            agree[t, i] = (same & both).sum() / max(both.sum(), 1)
    by_name = [int(m.group(1)) if (m := re.fullmatch(r"mouse_(\d+)", nm)) else -1 for nm in names]
    # A track with (almost) no poses in the clip can't be checked; that is not a mismatch.
    verdict = []
    for t, i in enumerate(by_name):
        if i < 0 or i >= ref.shape[1]:
            verdict.append("no identity by that name")
        elif compared[t, i] < MIN_COMPARED:
            verdict.append("too few poses to check")
        else:
            verdict.append("same mouse" if agree[t, i] >= 0.99 else "different poses")
    return {"tracks": names, "identity_of_track": by_name, "verdict": verdict,
            "agreement": agree.round(4).tolist(), "frames_compared": compared.tolist(),
            "ok": not any(v in ("different poses", "no identity by that name") for v in verdict),
            "all_checked": all(v == "same mouse" for v in verdict)}


def find_record(video: dict, by_key: dict, by_stem: dict) -> dict | None:
    if video.get("source_video") and source_key(video["source_video"]) in by_key:
        return by_key[source_key(video["source_video"])]
    m = _STEM.match(video["video_id"])
    return by_stem.get(m.group(1)) if m else None


def cmd_project(a):
    share, cache = Path(a.share), Path(a.cache)
    proj = Path(a.project).expanduser()
    meta = json.loads((proj / "project.json").read_text())
    labeled = {p.stem for p in (proj / "labels").glob("*.parquet")}
    videos = [v for v in meta["videos"] if a.all or v["video_id"] in labeled]
    if a.clips:
        videos = [v for v in videos if v["video_id"] in set(a.clips)]
    records = load_records(share)
    by_key = {source_key(r["slp_path"]): r for r in records}
    by_stem = {r["reid_stem"]: r for r in records}
    plan, skipped = [], {}
    for v in videos:
        r = find_record(v, by_key, by_stem)
        if r is None:
            skipped[v["video_id"]] = "no recording of this clip in Tom's run (batch 18 or not HCM?)"
        elif not v.get("source_frames"):
            skipped[v["video_id"]] = "the clip doesn't record its source frames"
        else:
            plan.append((v, r))
    recs = list({r["recording_id"]: r for _, r in plan}.values())
    print(f"{len(videos)} clip(s), {len(plan)} matched to {len(recs)} recording(s), {len(skipped)} skipped")
    results = run_recordings(recs, share, cache, a.workers)
    out = Path(a.out).expanduser() if a.out else proj / "syllables" / KMEANS
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index.setdefault("_model", {"representation": REPRESENTATION, "kmeans": KMEANS,
                                "kmeans_sha256": KMEANS_SHA256, "source": f"{TOM_REL} (Tom Han)",
                                "missing": -1})
    for vid, why in skipped.items():
        index[vid] = {"status": "skipped", "why": why}
    for v, r in plan:
        rid = r["recording_id"]
        rec_npz = cache / KMEANS / f"{rid}.npz"
        if not rec_npz.exists():
            index[v["video_id"]] = {"status": "failed", "recording_id": rid,
                                    "why": results.get(rid, {}).get("error")
                                    or results.get(rid, {}).get("status")}
            continue
        s, e = map(int, v["source_frames"])
        ident = identity_check(v["slp_path"], r, share, s, e)
        with np.load(rec_npz) as z:
            syl = z["syllable"]
        clip = np.full((int(v["n_frames"]), len(ident["tracks"])), -1, dtype=np.int16)
        hi = min(e, len(syl))
        for t, i in enumerate(ident["identity_of_track"]):
            if 0 <= i < syl.shape[1] and hi > s:
                clip[: hi - s, t] = syl[s:hi, i]
        np.save(out / f"{v['video_id']}.npy", clip)
        tom = check_against_tom(rec_npz, Path(a.tom_counts))
        index[v["video_id"]] = {
            "status": "ok" if ident["ok"] else "identity_mismatch", "recording_id": rid,
            "stem": r["reid_stem"], "batch": r["batch_id"], "genotype": r["experiment"],
            "age_at_recording_start": r["age"], "source_frames": [s, e],
            "frames_with_syllable": (clip >= 0).mean(axis=0).round(4).tolist(),
            "identity_check": ident, "tom_check": tom}
        vs_tom = ("exact" if tom.get("match") else
                  f"{tom['frames_in_another_syllable']} of {tom['assigned_frames']} frames differ"
                  if tom.get("checked") and tom.get("valid_frames_equal") else tom.get("why", "differs"))
        print(f"  {v['video_id']}: frames with a syllable per track "
              f"{index[v['video_id']]['frames_with_syllable']}; vs Tom's counts: {vs_tom}; "
              f"tracks: {', '.join(ident['verdict'])}"
              + ("" if ident["ok"] else "   <-- see index.json"))
    index_path.write_text(json.dumps(index, indent=1))
    print(f"wrote {out}")


def cmd_recording(a):
    share, cache = Path(a.share), Path(a.cache)
    records = load_records(share)
    r = next((x for x in records if a.recording in (x["recording_id"], x["reid_stem"])), None)
    if r is None:
        sys.exit(f"{a.recording} is not in Tom's extraction manifest")
    print(json.dumps(tom_status(share, r["recording_id"]) or {}, indent=1))
    res = run_recordings([r], share, cache, 1)[r["recording_id"]]
    print(res)
    rec_npz = cache / KMEANS / f"{r['recording_id']}.npz"
    if a.check and rec_npz.exists():
        print(json.dumps(check_against_tom(rec_npz, Path(a.tom_counts)), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--share", default="/Volumes/talmo", help="where the talmo share is mounted")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="per-recording results + scratch")
    ap.add_argument("--tom-counts", default=str(DEFAULT_TOM_COUNTS),
                    help="extracted data/syllables archive (assignments/) to check against")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recording", help="one whole recording, by recording id or stem")
    p.add_argument("recording")
    p.add_argument("--check", action="store_true", help="compare with Tom's per-chunk counts")
    p.set_defaults(fn=cmd_recording)
    p = sub.add_parser("project", help="every labeled clip of a labeler project")
    p.add_argument("project")
    p.add_argument("--all", action="store_true", help="every clip, not just the labeled ones")
    p.add_argument("--clips", nargs="+", help="only these video ids")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", help="default <project>/syllables/" + KMEANS)
    p.set_defaults(fn=cmd_project)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
