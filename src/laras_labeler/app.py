"""FastAPI app factory (v0a): project-scoped frames, poses, behaviors, labels (PLAN.md §8).

Routes are inlined for now; they move to routers/ as the surface grows (training, predict).
"""

from __future__ import annotations

from pathlib import Path

import contextlib
import json
import math
import shutil
import threading
import time

import numpy as np
from fastapi import Body, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from fastapi.staticfiles import StaticFiles

from . import clip_info, config, hcm_roi, hidra, objects, poseio, trainpreview
from . import scale as pxscale
from .config import Settings
from .events import EventLog, rounds_csv
from .features import quick_series, resolve_roles
from .featurestore import FeatureStore
from .importers import Importer
from .jobs import TERMINAL, JobCancelled, JobManager, raise_if_cancelled
from .labels import LabelStore, obj_ids
from .predict import CANDIDATE_ORDERS, Predictor
from .project import DEFAULT_FEATURE_CONFIG, ProjectStore
from .training import Trainer
from .video import VideoManager

_IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}


class NewProject(BaseModel):
    name: str


class EventBatch(BaseModel):
    """A flush from the browser's annotation-event queue (events.py). `events` stays untyped: the
    log is append-only and read by tolerant consumers, so a new event field must never need a
    server change to be recorded."""
    session: str
    events: list[dict] = Field(default_factory=list)


class NewVideo(BaseModel):
    video_path: str
    slp_path: str | None = None


class SetObjectRois(BaseModel):
    """Arena-object outlines for one clip, by object NAME: {"tunnel": [[x, y], ...], ...}. A name the
    project's object list doesn't have is added to it. With `view`, the outlines are for that camera
    view of the clip (display only); without, for the clip's own video, where they feed the object
    features and the object suggestion. The whole set is replaced; {} clears it."""
    rois: dict[str, list[list[float]]]
    view: str | None = None


class NewView(BaseModel):
    """Another camera's video of a clip's frames, with that camera's poses (project.add_view)."""
    name: str
    video_path: str
    slp_path: str | None = None


class NewBehavior(BaseModel):
    name: str
    color: str | None = None
    key: str | None = None
    feature_set: str | None = None   # explicit choice; if omitted, one is auto-suggested from the name


class SetSpout(BaseModel):
    x: float | None = None   # video pixel coords; both None clears the spout
    y: float | None = None


class SetSocialWindow(BaseModel):
    start_frame: int | None = None   # half-open [start_frame, end_frame); both None clears the window
    end_frame: int | None = None


class SetSpoutRoi(BaseModel):
    points: list[list[float]] | None = None   # [[x,y], ...] polygon vertices; None/empty clears the ROI

    @field_validator("points")
    @classmethod
    def _xy_pairs(cls, v):
        if v is not None and any(len(p) != 2 for p in v):
            raise ValueError("each ROI point must be exactly [x, y]")
        return v


class EditBehavior(BaseModel):
    name: str | None = None
    color: str | None = None
    key: str | None = None
    feature_set: str | None = None   # None keeps current; 'all'|'spout'|'cage'|'spout_cage'|'no_social'|'pose'|'social'|'social_pose'|'objects'|'objects_pose'
    directed: bool | None = None      # social behavior: each bout records an actor->target pair (independent of any HiDRA head)
    object_directed: bool | None = None   # each Happening bout records the object it is on (objects.py)


class ReviewedBout(BaseModel):
    vid: str
    track: int
    start: int
    end: int
    label_value: int | None = None
    action: str = "reviewed"   # 'add' -> mark reviewed; 'remove' -> un-review


class LabelSpan(BaseModel):
    behavior_id: int
    track: int = 0
    start: int
    end: int
    value: int = Field(ge=0, le=2)  # 1 = Happening, 0 = Not-happening, 2 = Unknown (saved, excluded from training)
    source: str = "manual"          # provenance: 'manual' (painted) | 'candidate' (accepted from review) | 'imported'
    target: int = -1                # recipient track for a DIRECTED bout; -1 = self / undirected (default keeps old clients working)
    object: str = ""                # what an OBJECT-DIRECTED bout is on: object ids (objects.py) joined with "+"; "" = none


class ImportRequest(BaseModel):
    csv_path: str
    behavior_col: str = "behavior"
    start_col: str = "start"
    end_col: str = "end"
    units: str = "frames"          # 'frames' | 'seconds'
    coverage: str = "complete"     # 'complete' (sample negatives) | 'partial'
    neg_ratio: float = 1.0


class ImportEventsRequest(BaseModel):
    json_path: str
    track: int | None = None       # None = all tracks (whole-frame); int = one track


def create_app(settings: Settings, store: ProjectStore) -> FastAPI:
    app = FastAPI(title="laras-labeler", version="0.1.0")

    # index.html is served by StaticFiles; without this the browser heuristically caches it and can
    # keep running stale UI code after an edit. no-cache forces revalidation (ETag 304 keeps it cheap).
    @app.middleware("http")
    async def _no_cache_html(request, call_next):
        resp = await call_next(request)
        ctype = resp.headers.get("content-type", "")
        if ctype.startswith("text/html") and "cache-control" not in resp.headers:
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    vm = VideoManager(store, settings.frame_cache_size, settings.jpeg_quality)
    labels = LabelStore(store)
    features = FeatureStore(store, vm)
    jobs = JobManager()
    trainer = Trainer(store, labels, features)
    predictor = Predictor(store, features, trainer, labels)
    importer = Importer(store, labels, vm)
    elog = EventLog(store)

    # Persisted HiDRA paths (set from the GUI) take effect before the first probe, so a restart
    # comes back configured instead of looking unconfigured until someone re-enters them.
    _saved = config.load_app_settings(settings.projects_root)
    if _saved.get("hidra_home") or _saved.get("hidra_python"):
        hidra.configure(_saved.get("hidra_home"), _saved.get("hidra_python"))
    # The HCM database URL: from HCM_DATABASE_URL when it is exported (and remembered from then on),
    # else the one remembered from an earlier start. Never sent to the browser.
    hcm_roi.use_database_url(settings.projects_root)
    app.state.settings = settings
    app.state.store = store
    app.state.vm = vm
    app.state.labels = labels
    app.state.features = features
    app.state.jobs = jobs
    app.state.trainer = trainer
    app.state.predictor = predictor
    app.state.events = elog

    def _behavior(pid: str, bid: int):
        proj = _proj(pid)
        if not any(b["id"] == bid for b in proj.behaviors):
            raise HTTPException(404, "behavior not found")
        return proj

    def _proj(pid: str):
        proj = store.get(pid)
        if proj is None:
            raise HTTPException(404, "project not found")
        return proj

    def _video(pid: str, vid: str):
        proj = _proj(pid)
        if proj.video(vid) is None:
            raise HTTPException(404, "video not found")
        return proj

    def _auto_scale(entry: dict) -> dict | None:
        """The px/cm this clip's poses can supply on their own (a sidecar measured by the pose
        converter from the camera calibration) -- see scale.py for the rules, including what happens
        when the video's size differs from the one the scale was measured on."""
        return pxscale.auto_scale(entry.get("slp_path"), entry.get("width"), entry.get("height"))

    def _effective_ppc(proj, entry: dict) -> tuple[float | None, str | None]:
        """px/cm for HiDRA and where it came from. Precedence: a value typed for THIS clip, then a
        project-wide one, then a value MEASURED from the camera calibration. Never a guess: with none
        of the three the caller must refuse to run, as it always did."""
        v = entry.get("pix_per_cm")
        if v:
            return float(v), "video"
        v = proj.manifest.get("pix_per_cm")
        if v:
            return float(v), "project"
        auto = _auto_scale(entry)
        if auto and auto.get("usable"):
            return float(auto["pix_per_cm"]), "calibration"
        return None, None

    def _no_scale_message(entry: dict, what: str) -> str:
        auto = _auto_scale(entry)
        found = (f" A calibration scale was found next to the poses but cannot be used: {auto['why']}."
                 if auto and not auto.get("usable") else "")
        return (f"no pixels-per-cm for {what}. HiDRA's features are in centimetres, so a scale is required "
                "— type px/cm for the video, or (for sDANNCE poses) convert them with "
                "lab_scripts/dannce_to_slp.py, which measures it from the camera calibration." + found)

    # HiDRA runs ONE AT A TIME on this machine. A run needs roughly 10 GiB of GPU memory and a scratch folder
    # keyed by the head, so overlapping runs -- a second Predict click while the first is still going, or
    # several clicks each of which runs every bound head -- either exhaust the GPU ("CUDA out of memory") or
    # delete each other's scratch files ("FileNotFoundError ... _work/perlab_allbeh/..."), and the jobs die.
    # A later request now waits its turn and says so in its progress line instead of crashing.
    _hidra_lock = threading.Lock()

    @contextlib.contextmanager
    def _hidra_exclusive(progress, what: str):
        if not _hidra_lock.acquire(blocking=False):
            progress(1, f"waiting for another HiDRA job to finish before {what} …")
            while not _hidra_lock.acquire(timeout=0.5):
                raise_if_cancelled()        # Stop while waiting for its turn: leave the queue
        try:
            yield
        finally:
            _hidra_lock.release()

    def _is_hcm_clip(entry: dict, vid: str) -> bool:
        """A clip cut from an HCM recording: its name says which one (clip_001_..._cam_06.11...), or a
        re-ID clip linked to one (source_video, from its clips.summary.json). Its outlines come from the
        HCM database. Any other experiment's clip has none to come, and draws them by hand."""
        return bool(entry.get("source_video") or hcm_roi.recording_like(vid))

    def _meta(pid: str, vid: str) -> dict:
        proj = store.get(pid)
        entry = proj.video(vid) or {}
        fc = proj.manifest.get("feature_config", {})
        # effective arena landmarks for THIS clip: a per-clip value overrides the project-wide default
        eff = {k: (entry[k] if entry.get(k) is not None else fc.get(k)) for k in ("spout", "spout_roi", "cage_roi")}
        # pix_per_cm is per-clip only (never a project default -- see set_video_scale). It has to be
        # in this payload because the GUI's HiDRA field reads it from here: without it the field was
        # always blank and the "set px/cm" warning never cleared, so Predict looked permanently
        # gated even on a clip whose scale was set and which Predict would have run.
        # The feeder outlines are per clip only (no project default: a feeder moves). roi_checked: the
        # clip's own recording has been asked, so a missing feeder outline is an answer, not a pending fetch.
        return {**vm.meta(pid, vid), "features": features.status(pid, vid),
                "pix_per_cm": entry.get("pix_per_cm"),
                "pix_per_cm_auto": _auto_scale(entry), "role": entry.get("role"),
                "hcm_clip": _is_hcm_clip(entry, vid),
                "social_start": entry.get("social_start"), "social_end": entry.get("social_end"), **eff,
                **{k: entry.get(k) for k in hcm_roi.FEEDER_FIELDS},
                "roi_checked": "roi_recording_status" in entry,
                "roi_recording_status": entry.get("roi_recording_status"),
                # other camera views (display only): the switcher lists the clip's own view first
                "main_view": proj.main_view_name(entry),
                "views": [{**{k: w.get(k) for k in ("name", "width", "height", "has_poses")},
                           "object_rois": [{"name": n, "points": pts} for n, pts in (w.get("object_rois") or {}).items()]}
                          for w in entry.get("views", [])],
                # arena-object outlines on the clip's own video (object features, the object suggestion)
                "object_rois": _object_rois_meta(proj, entry),
                # age, genotype, the mice in the cage ... (clip_info.py): as last fetched, or what the clip's
                # name alone says until a refresh has run (fetched_at None)
                "clip_info": entry.get("clip_info") or clip_info.name_only(entry)}

    # Every background job is timed into the annotation event log (events.py). Round timings need to
    # separate the human's time from the machine's, and the machine's time has to be recorded where the
    # human can't lose it — the browser is closed at the end of a session, the log is not.
    def _timed_job(kind: str, pid: str, fn, meta: dict, summary=lambda r: {}, job_kind: str | None = None):
        ctx = {k: v for k, v in meta.items() if k != "pid"}
        elog.log(pid, "job_start", kind=kind, **ctx)

        def wrapped(progress):
            t0 = time.perf_counter()
            try:
                r = fn(progress) or {}
            except JobCancelled:
                elog.log(pid, "job_done", kind=kind, status="cancelled",
                         seconds=round(time.perf_counter() - t0, 2), **ctx)
                raise
            except Exception as e:  # noqa: BLE001
                elog.log(pid, "job_done", kind=kind, status="error", error=str(e)[:300],
                         seconds=round(time.perf_counter() - t0, 2), **ctx)
                raise
            # merged, not two ** expansions: a summary key that collided with a ctx key would raise
            # TypeError here and fail a job whose work had already succeeded
            elog.log(pid, "job_done", kind=kind, status="done",
                     seconds=round(time.perf_counter() - t0, 2), **{**ctx, **summary(r)})
            return r

        return jobs.start(job_kind or kind, wrapped, meta=meta)

    def _train_summary(r: dict) -> dict:
        m = r.get("metrics") or {}
        return {"version": r.get("version"), "trained_at": r.get("trained_at"),
                "ap": m.get("average_precision"), "f1": m.get("f1"),
                "precision": m.get("precision"), "recall": m.get("recall"),
                "n_pos": r.get("n_pos"), "n_neg": r.get("n_neg"),
                "n_pos_bouts": r.get("n_pos_bouts"), "n_neg_bouts": r.get("n_neg_bouts"),
                "n_seed_bouts": r.get("n_seed_bouts"), "n_candidate_bouts": r.get("n_candidate_bouts"),
                "train_seconds": r.get("train_seconds"), "feature_seconds": r.get("feature_seconds"),
                "n_videos": len(r.get("videos_used") or []),
                "predicted_videos": len((r.get("predict") or {}).get("videos") or [])}

    def _hidra_train_summary(r: dict) -> dict:
        """What a LABTAIL fine-tune produced, for the round it closes.

        Deliberately no `ap`: HiDRA's fine-tune does not report one back through this path, and the
        rounds table showing a blank there is honest, where borrowing the project model's AP would
        not be. `engine` is what tells the two apart when a project mixes them.

        `version` carries the checkpoint, because the round record has a `version` column that the
        native path fills and this one otherwise would not: a round you cannot trace to the model
        it produced is a row you cannot check anything against later."""
        return {"engine": "hidra", "lab": r.get("lab"), "action": r.get("action"),
                "version": r.get("checkpoint"), "backend": r.get("backend"),
                "n_pos_bouts": r.get("bouts"), "n_spans": r.get("spans"),
                "n_videos": r.get("videos"), "train_on": r.get("train_on"),
                "clips": r.get("clips")}

    # Feature pre-warm: the first Train computes any missing feature cache lazily (a multi-minute cold
    # cost that lands inside the human-in-the-loop window). Instead we fire that same background compute
    # as soon as a clip is added or the project is opened, so by train time the cache is already warm.
    # Fire-and-forget + de-duped against in-flight warms; repeated calls (e.g. project-state polls) are
    # cheap no-ops once a clip is ready or already warming.
    #
    # BOUNDED, because a big project makes the naive version dangerous. Opening a 99-clip longitudinal
    # project with evicted caches used to start 99 jobs at once — 99 OS threads, each a single-threaded
    # build peaking around 700 MB RSS, all racing to write 104.4 MiB of features, i.e. ~10 GiB onto a
    # volume that may have less than that free. Three guards, in order of what they protect:
    #   PREWARM_MAX_INFLIGHT  how many actually compute at once (the RAM/CPU bound)
    #   PREWARM_MAX_PER_CALL  how many get queued per call (the thread-count bound); the rest stay cold
    #                         and warm on the next project-open poll or lazily at train time
    #   PREWARM_MIN_FREE_GIB  refuse entirely when the disk is nearly full — filling the boot volume is
    #                         far worse than a slow first Train
    PREWARM_MAX_INFLIGHT = 2
    PREWARM_MAX_PER_CALL = 12
    PREWARM_MIN_FREE_GIB = 3.0
    _prewarming: set = set()
    _prewarm_lock = threading.Lock()
    _prewarm_slots = threading.Semaphore(PREWARM_MAX_INFLIGHT)

    def _free_gib(path) -> float:
        # shutil.disk_usage is cross-platform (os.statvfs is POSIX-only, absent on Windows);
        # .free is the same "available to this user" figure statvfs reports as f_bavail.
        try:
            return shutil.disk_usage(path).free / 2 ** 30
        except OSError:
            return float("inf")

    def _prewarm_features(pid: str, vids=None) -> list[str]:
        proj = store.get(pid)
        if proj is None:
            return []
        explicit = vids is not None      # an explicit add/upload is always worth one warm
        if vids is None:
            vids = [v["video_id"] for v in proj.videos]
        free = _free_gib(proj.path)
        if free < PREWARM_MIN_FREE_GIB:
            return []
        started = []
        for vid in vids:
            if not explicit and len(started) >= PREWARM_MAX_PER_CALL:
                break
            entry = proj.video(vid)
            if not entry or not entry.get("has_poses"):
                continue
            if features.status(pid, vid).get("status") == "ready":   # warm already (incl. source_missing)
                continue
            with _prewarm_lock:
                if (pid, vid) in _prewarming:
                    continue
                _prewarming.add((pid, vid))

            def _fn(progress, _pid=pid, _vid=vid):
                try:
                    with _prewarm_slots:
                        # re-check under the slot: the cache may have been built while we queued, and
                        # the disk may have filled up behind us.
                        if features.status(_pid, _vid).get("status") == "ready":
                            return {"skipped": "already ready"}
                        if _free_gib(store.get(_pid).path) < PREWARM_MIN_FREE_GIB:
                            return {"skipped": "low disk"}
                        return features.compute(_pid, _vid, progress)
                finally:
                    with _prewarm_lock:
                        _prewarming.discard((_pid, _vid))

            _timed_job("features", pid, _fn, {"pid": pid, "video_id": vid, "reason": "prewarm"},
                       job_kind="prewarm")
            started.append(vid)
        return started

    # Self-heal ROI auto-load: the per-clip DB fetch is best-effort and gives up silently on any hiccup
    # (a transient DB/VPN blip leaves a clip without ROIs). On project open, retry the fetch in the
    # BACKGROUND (never blocks the request on the DB) for any pose clip still missing an ROI — capped at
    # a few tries per clip so a camera that genuinely has no ROI isn't re-queried forever.
    _roi_loading: set = set()
    _roi_attempts: dict = {}
    _MAX_ROI_TRIES = 3

    def _link_source(entry: dict) -> bool:
        """Record which HCM recording a re-ID clip was cut from (its clips.summary.json says; its name
        doesn't), so its ROIs can be looked up -- and still can after the clip's folder moves. True if
        the entry changed."""
        if entry.get("source_video"):
            return False
        src = hcm_roi.source_recording(entry)
        if not src:
            return False
        entry["source_video"], entry["source_frames"] = src["video"], src["frames"]
        return True

    def _rois_settled(v: dict) -> bool:
        """Nothing left to ask the DB for: wall and spout set, and the feeder either set or already looked
        for in this clip's own recording (`roi_recording_status` is recorded once the DB has answered;
        a recording with no feeder outline has none to find on a retry)."""
        if not (v.get("cage_roi") and v.get("spout_roi")):
            return False
        return all(v.get(f) for f in hcm_roi.FEEDER_FIELDS) or "roi_recording_status" in v

    def _roi_snapshot(entry: dict) -> list:
        """What a ROI fetch can change on a clip -- including whether `roi_recording_status` exists at
        all, since a recording-status of None (no recording found) is still an answer worth saving."""
        return [entry.get(k, "<absent>") for k in (*hcm_roi.ROI_FIELDS, "roi_recording_status")]

    def _apply_rois(entry: dict, got: dict, overwrite: bool = False) -> dict:
        """Copy fetched polygons onto a clip (missing ones only, unless overwrite) -> the fields set."""
        set_fields = {}
        for field in hcm_roi.ROI_FIELDS:
            if got.get(field) and (overwrite or not entry.get(field)):
                entry[field] = set_fields[field] = got[field]
        if "recording_status" in got:
            entry["roi_recording_status"] = got["recording_status"]
        return set_fields

    def _autoload_missing_rois(pid: str) -> None:
        """Fetch the outlines of every clip still missing one, in ONE background job, one clip at a time.
        (It used to start a job per clip, so a project with ~200 new clips opened ~200 connections to the
        shared lab database at once.) Stops at the first lookup that gets nothing back -- the database is
        down, unreachable or not configured -- so it never hammers it clip after clip."""
        from . import hcm_roi
        proj = store.get(pid)
        if proj is None:
            return
        todo = []
        with _prewarm_lock:
            for v in proj.videos:
                key = (pid, v["video_id"])
                if (not v.get("has_poses") or _rois_settled(v) or key in _roi_loading
                        or _roi_attempts.get(key, 0) >= _MAX_ROI_TRIES):
                    continue
                # a clip with no camera to look up (another experiment's) is not an HCM clip: skip it,
                # or its instant empty answer would stop the lookups of the HCM clips after it
                if not (hcm_roi.camera_of(v["video_id"]) or v.get("source_video") or hcm_roi.source_recording(v)):
                    continue
                _roi_loading.add(key)
                _roi_attempts[key] = _roi_attempts.get(key, 0) + 1
                todo.append(v["video_id"])
        if not todo:
            return

        def _fn(progress, _pid=pid, _todo=tuple(todo)):
            done = 0
            try:
                for vid in _todo:
                    entry = store.get(_pid).video(vid)
                    if entry is None:
                        continue
                    linked = _link_source(entry)
                    got = hcm_roi.fetch_rois(vid, source_video=entry.get("source_video"))
                    before = _roi_snapshot(entry)
                    _apply_rois(entry, got)
                    if linked or before != _roi_snapshot(entry):
                        store.get(_pid).save()
                    done += 1
                    with _prewarm_lock:
                        _roi_loading.discard((_pid, vid))
                    progress(int(100 * done / len(_todo)), f"outlines {done}/{len(_todo)}")
                    if not got:                        # no answer: don't try the rest now
                        break
            finally:
                with _prewarm_lock:
                    for vid in _todo[done:]:           # not tried: free them, and give their attempt back
                        _roi_loading.discard((_pid, vid))
                        _roi_attempts[(_pid, vid)] = max(0, _roi_attempts.get((_pid, vid), 1) - 1)
            return {"looked_up": done, "of": len(_todo)}

        jobs.start("roi-autoload", _fn, meta={"pid": pid, "clips": len(todo)})

    # Clip info (clip_info.py): one refresh job per project at a time, over the clips asked for, through ONE
    # database connection, saving the project once at the end -- or on Stop, keeping what was fetched.
    _info_jobs: dict = {}      # pid -> {"job": its Job, "todo": its clip list (grows: _clip_info_on_add), "closed"}

    def _clip_info_job(pid: str, vids=None, missing_only: bool = False, queue: bool = False):
        """(the job, started now?) -- the project's running clip-info job if there is one, else a new one over
        `vids` (all clips when None), skipping clips that already have clip info when `missing_only`. (None,
        False) when there is nothing to do. `queue` (a clip just added): while a job runs, `vids` join the end
        of its list instead of waiting for the next refresh."""
        proj = store.get(pid)
        if proj is None:
            return None, False
        with _prewarm_lock:
            run = _info_jobs.get(pid)
            if run is not None and run["job"].status not in TERMINAL and not (queue and run["closed"]):
                if queue and not run["closed"]:
                    run["todo"].extend(v for v in vids or () if v not in run["todo"])
                return run["job"], False
            want = None if vids is None else set(vids)
            todo = [v["video_id"] for v in proj.videos
                    if (want is None or v["video_id"] in want) and not (missing_only and clip_info.has_info(v))]
            if not todo:
                return None, False
            run = {"todo": todo, "closed": False}

            def _fn(progress, _pid=pid, _run=run):
                got: dict = {}
                counts = {"clips": 0, "fetched": 0, "asked": 0, "from_db": 0, "no_recording": 0, "db_errors": 0}
                first_error = None
                cache: dict = {}                     # one read of each folder's clips.summary.json
                todo, i = _run["todo"], 0
                try:
                    with clip_info.DBSession() as db:
                        while True:
                            with _prewarm_lock:      # a clip added meanwhile is on the list now, or never
                                if i >= len(todo):
                                    _run["closed"] = True
                                    break
                                vid, n = todo[i], len(todo)
                            i += 1
                            progress(int(100 * (i - 1) / n), f"looking up clip {i} of {n}")   # ■ Stop lands here
                            p = store.get(_pid)
                            entry = p.video(vid) if p else None
                            if entry is None:
                                continue
                            info = clip_info.compute(entry, db, cache)
                            got[vid] = info
                            counts["fetched"] += 1
                            if info.get("recording"):         # an HCM clip: the database was (or would be) asked
                                counts["asked"] += 1
                            if info["db_error"]:              # (it may keep what an earlier lookup read)
                                counts["db_errors"] += 1
                                first_error = first_error or info["db_error"]
                            elif info["db_found"]:
                                counts["from_db"] += 1
                            elif info["db_found"] is False:
                                counts["no_recording"] += 1
                        progress(100, f"looked up {len(todo)} of {len(todo)}")
                finally:
                    with _prewarm_lock:
                        _run["closed"] = True
                    counts["clips"] = len(todo)
                    p = store.get(_pid)
                    if p is not None and got:
                        for vid, info in got.items():
                            entry = p.video(vid)
                            if entry is not None:
                                entry["clip_info"] = info
                        p.save()
                return {**counts, "db_error": first_error}

            job = jobs.start("clip-info", _fn, meta={"pid": pid, "clips": len(todo)})
            run["job"] = job
            _info_jobs[pid] = run
        return job, True

    def _clip_info_on_add(pid: str, entry: dict) -> None:
        """A new clip: what its name and planner summary say at once (no database), then its database
        details in the background: a job of its own, or the end of the project's running one."""
        try:
            entry["clip_info"] = clip_info.compute(entry, None)
        except Exception:  # noqa: BLE001  -- never let clip info stop a clip being added
            return
        _clip_info_job(pid, [entry["video_id"]], missing_only=True, queue=True)

    # ---- projects & videos ----
    @app.get("/api/projects")
    def list_projects():
        return [{"pid": p.pid, "name": p.name, "videos": [v["video_id"] for v in p.videos]}
                for p in store.list()]

    @app.post("/api/projects")
    def create_project(body: NewProject):
        p = store.create(body.name)
        return {"pid": p.pid, "name": p.name}

    @app.get("/api/projects/{pid}")
    def get_project(pid: str):
        p = _proj(pid)
        # A project carried from another machine points at that machine's paths. Try the cheap,
        # unambiguous repair first (its own media/ dir, and any root it was pointed at before) so a
        # self-contained project folder just opens; whatever is still missing is reported to the GUI,
        # which asks the user where the media lives.
        try:
            for r in p.relink_media().get("relinked", []):
                vm.forget(pid, r["video_id"])
        except Exception:  # noqa: BLE001  -- never let a media scan block opening a project
            pass
        _prewarm_features(pid)              # warm feature caches on project open so the first Train is fast
        _autoload_missing_rois(pid)         # background-retry ROI fetch for clips still missing one (self-heals transient DB blips)
        return {
            "pid": p.pid, "name": p.name,
            "behaviors": p.behaviors,
            "objects": objects.project_objects(p),   # what an object-directed bout can be on (objects.py)
            "videos": [_meta(pid, v["video_id"]) for v in p.videos],
            "spout": p.manifest.get("feature_config", {}).get("spout"),   # [x,y] arena landmark, shared across clips
            "spout_roi": p.manifest.get("feature_config", {}).get("spout_roi"),   # [[x,y],...] polygon region
            "cage_roi": p.manifest.get("feature_config", {}).get("cage_roi"),   # [[x,y],...] cage-boundary polygon
            "media": p.media_status(),   # which clips can't find their files here (see relink_media)
        }

    @app.get("/api/projects/{pid}/media")
    def media_status(pid: str):
        """Which of this project's clips can find their video/.slp on this machine."""
        return _proj(pid).media_status()

    @app.post("/api/projects/{pid}/media/relink")
    def relink_media(pid: str, body: dict = Body(...)):
        """Point a project at its media after it has moved machines.

        Searches `root` (recursively) for files with the same names the manifest is missing and
        rewrites those paths. Labels, features and models are keyed by video_id, not by path, so they
        all survive; only the pointer to the pixels changes.
        """
        proj = _proj(pid)
        root = str(body.get("root") or "").strip()
        if not root:
            raise HTTPException(400, "a media folder is required")
        rp = Path(root).expanduser()
        if not rp.is_dir():
            raise HTTPException(400, f"not a folder on this machine: {rp}")
        r = proj.relink_media(rp)
        for item in r["relinked"]:
            vm.forget(pid, item["video_id"])          # drop the handle opened on the dead path
        if r["relinked"]:
            _prewarm_features(pid, [x["video_id"] for x in r["relinked"]])
        elog.log(pid, "media_relink", root=str(rp), found=len(r["relinked"]),
                 still_missing=r["n_missing"])
        return r

    @app.get("/api/projects/{pid}/feature-sets")
    def feature_sets_info(pid: str):
        """Exactly what each feature-set option feeds the model: the base signals (and column count) it
        selects, computed live from this project's real feature names — so it reflects the ROIs/features
        actually available and can't drift from the selection logic. Signals grouped by family."""
        from .featurestore import select_feature_cols
        p = _proj(pid)
        fnames = []
        for v in p.videos:                                    # first clip with computed features defines the families
            try:
                fn = features.meta(pid, v["video_id"]).get("feature_names")
            except (FileNotFoundError, ValueError):
                fn = None
            if fn:
                fnames = fn; break
        def family(b):
            if b.startswith("spout_roi"): return "spout ROI"
            if b.startswith("spout"): return "spout point"
            if b.startswith("cage"): return "cage ROI"
            if b.startswith("social"): return "social"
            if b.startswith("obj_"): return "objects"
            return "pose/kinematics"
        sets = {}
        for s in ["all", "spout", "spout_cage", "cage", "no_social", "pose", "social", "social_pose",
                  "objects", "objects_pose"]:
            cols = select_feature_cols(fnames, s) if fnames else []
            bases, seen = [], set()
            for c in cols:
                b = fnames[c].split("__")[0]
                if b not in seen:
                    seen.add(b); bases.append(b)
            groups: dict[str, list] = {}
            for b in bases:
                groups.setdefault(family(b), []).append(b)
            sets[s] = {"n_cols": len(cols), "n_signals": len(bases), "by_family": groups}
        return {"have_features": bool(fnames), "sets": sets}

    @app.put("/api/projects/{pid}/spout")
    def set_spout(pid: str, body: SetSpout):
        """Set (or clear) the shared arena-landmark point used by the distance-to-spout features.
        Lives in feature_config, so changing it invalidates the feature cache -> recompute + retrain."""
        p = _proj(pid)
        fc = p.manifest.setdefault("feature_config", dict(DEFAULT_FEATURE_CONFIG))
        fc["spout"] = None if body.x is None or body.y is None else [float(body.x), float(body.y)]
        p.save()
        return {"spout": fc["spout"]}

    @app.put("/api/projects/{pid}/spout-roi")
    def set_spout_roi(pid: str, body: SetSpoutRoi):
        """Set (or clear) the shared spout ROI polygon used by the spout-ROI features.
        Lives in feature_config, so changing it invalidates the feature cache -> recompute + retrain."""
        p = _proj(pid)
        fc = p.manifest.setdefault("feature_config", dict(DEFAULT_FEATURE_CONFIG))
        pts = body.points or []
        if pts and len(pts) < 3:
            raise HTTPException(400, "a spout ROI needs at least 3 points")
        fc["spout_roi"] = [[float(x), float(y)] for x, y in pts] if pts else None
        p.save()
        return {"spout_roi": fc["spout_roi"]}

    @app.put("/api/projects/{pid}/videos/{vid}/fps")
    def set_video_fps(pid: str, vid: str, body: dict = Body(...)):
        """Correct this clip's frame rate.

        fps is read from the container at import, and a container can be wrong: ours declares 30 for
        50 fps video. That is not cosmetic. HiDRA's features are in centimetres and SECONDS, so a
        1.667x error puts every speed and duration it sees out by the same factor and reads as a bad
        classifier rather than a bad number; this labeler's own feature windows are specified in
        seconds too. Until now the container's value was the only value and nothing could override
        it.

        Changing it drops this clip's feature cache, because those features were computed with the
        old rate baked into every window; they are rebuilt on the next prewarm or Train."""
        proj = _video(pid, vid)
        entry = proj.video(vid)
        v = body.get("fps")
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise HTTPException(400, "fps must be a number")
        if not (0.1 <= v <= 1000):
            raise HTTPException(400, "fps must be between 0.1 and 1000")
        if v != float(entry.get("fps") or 0):
            entry["fps"] = v
            proj.save()
            for f in (proj.path / "features" / f"{vid}.npy",
                      proj.path / "features" / f"{vid}.meta.json"):
                if f.exists():
                    f.unlink()
            vm.forget(pid, vid)          # its cached handle carries the old rate
            _prewarm_features(pid, [vid])
        return {"fps": entry["fps"], "features": features.status(pid, vid)}

    @app.put("/api/projects/{pid}/videos/{vid}/scale")
    def set_video_scale(pid: str, vid: str, body: dict = Body(...)):
        """Set (or clear) this clip's pixels-per-cm.

        Required before HiDRA can run: its features are in centimetres and seconds, so the scale is
        a model input, not a display setting. Deliberately never defaulted — a plausible-looking
        wrong scale silently changes every distance and speed the classifier sees, and the result
        looks like a bad head rather than a bad number. Set per clip because one project can hold
        recordings from cameras at different heights."""
        proj = _video(pid, vid)
        entry = proj.video(vid)
        v = body.get("pix_per_cm")
        if v in (None, ""):
            entry.pop("pix_per_cm", None)
        else:
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise HTTPException(400, "pix_per_cm must be a number")
            if not 0 < v < 10000:
                raise HTTPException(400, "pix_per_cm out of range")
            entry["pix_per_cm"] = v
        proj.save()
        return {"pix_per_cm": entry.get("pix_per_cm")}

    @app.put("/api/projects/{pid}/videos/{vid}/spout")
    def set_video_spout(pid: str, vid: str, body: SetSpout):
        """Set (or clear) THIS clip's spout point — overrides the project-wide default for this clip
        only (clips from different cameras carry their own landmark). Invalidates just this clip's cache."""
        p = _video(pid, vid)
        entry = p.video(vid)
        entry["spout"] = None if body.x is None or body.y is None else [float(body.x), float(body.y)]
        p.save()
        return {"spout": entry["spout"]}

    @app.put("/api/projects/{pid}/videos/{vid}/social-window")
    def set_social_window(pid: str, vid: str, body: SetSocialWindow):
        """Set (or clear) THIS clip's social window — the frame range where a second animal is
        actually in the arena (e.g. entry/exit times for a social session; left unset for an
        alone-condition control clip, which then behaves exactly as before). Labels outside it are
        clipped on write (see put_labels), training/candidates/metrics only ever see labeled or
        predicted frames inside it, and the feature cache is only computed for it (also invalidates
        the cache, since the window feeds compute_per_track_features's input slice)."""
        p = _video(pid, vid)
        entry = p.video(vid)
        n = entry["n_frames"]
        if body.start_frame is None or body.end_frame is None:
            entry["social_start"] = None
            entry["social_end"] = None
        else:
            s, e = int(body.start_frame), int(body.end_frame)
            if not (0 <= s < e <= n):
                raise HTTPException(400, f"social window must satisfy 0 <= start < end <= {n}")
            entry["social_start"] = s
            entry["social_end"] = e
        p.save()
        return {"social_start": entry["social_start"], "social_end": entry["social_end"]}

    @app.put("/api/projects/{pid}/videos/{vid}/spout-roi")
    def set_video_spout_roi(pid: str, vid: str, body: SetSpoutRoi):
        """Set (or clear) THIS clip's spout ROI polygon — overrides the project-wide default for this
        clip only. Invalidates just this clip's feature cache (per-clip feature hash)."""
        p = _video(pid, vid)
        entry = p.video(vid)
        pts = body.points or []
        if pts and len(pts) < 3:
            raise HTTPException(400, "a spout ROI needs at least 3 points")
        entry["spout_roi"] = [[float(x), float(y)] for x, y in pts] if pts else None
        p.save()
        return {"spout_roi": entry["spout_roi"]}

    @app.put("/api/projects/{pid}/cage-roi")
    def set_cage_roi(pid: str, body: SetSpoutRoi):
        """Set (or clear) the shared cage-boundary ROI polygon used by the cage-ROI features
        (wall distance + normalized cage position). Lives in feature_config -> invalidates the
        feature cache -> recompute + retrain."""
        p = _proj(pid)
        fc = p.manifest.setdefault("feature_config", dict(DEFAULT_FEATURE_CONFIG))
        pts = body.points or []
        if pts and len(pts) < 3:
            raise HTTPException(400, "a cage ROI needs at least 3 points")
        fc["cage_roi"] = [[float(x), float(y)] for x, y in pts] if pts else None
        p.save()
        return {"cage_roi": fc["cage_roi"]}

    @app.put("/api/projects/{pid}/videos/{vid}/cage-roi")
    def set_video_cage_roi(pid: str, vid: str, body: SetSpoutRoi):
        """Set (or clear) THIS clip's cage-boundary ROI polygon — overrides the project-wide default
        for this clip only (clips from different cameras carry their own cage). Invalidates just this
        clip's feature cache (per-clip feature hash)."""
        p = _video(pid, vid)
        entry = p.video(vid)
        pts = body.points or []
        if pts and len(pts) < 3:
            raise HTTPException(400, "a cage ROI needs at least 3 points")
        entry["cage_roi"] = [[float(x), float(y)] for x, y in pts] if pts else None
        p.save()
        return {"cage_roi": entry["cage_roi"]}

    @app.post("/api/projects/{pid}/videos/{vid}/autoload-roi")
    def autoload_roi(pid: str, vid: str, overwrite: bool = False):
        """Best-effort: fill THIS clip's cage, spout and feeder ROIs from the HCM database, preferring
        the clip's own recording and falling back per class to the camera's medoid polygon (never for
        the feeder -- see hcm_roi.RECORDING_ONLY). Only fills a MISSING ROI unless overwrite=true.
        Silently no-ops (set: {}) if the DB is unreachable (off-VPN), sqlalchemy isn't installed, the
        camera can't be parsed, or no valid polygon exists — so video loading never depends on it.
        `source` reports which polygon each field came from; `recording_status` is the recording's
        rois status (e.g. 'valid-no-feeder-cage'), `checked` whether the DB answered at all."""
        p = _video(pid, vid)
        entry = p.video(vid)
        before = _roi_snapshot(entry)
        linked = _link_source(entry)
        got = hcm_roi.fetch_rois(vid, source_video=entry.get("source_video"))
        set_fields = _apply_rois(entry, got, overwrite)
        if linked or before != _roi_snapshot(entry):
            p.save()
        # `rois`: the clip's outlines as saved now. The background fetch on project open can fill them
        # before this request runs; `set` is then empty, but the GUI still has to draw them.
        # `unavailable`: why the database couldn't be asked at all (no driver, no HCM_DATABASE_URL, a clip
        # name with no camera), or that it didn't answer. None when it answered. The GUI says so instead
        # of silently showing a clip with no outlines.
        unavailable = None if got else (hcm_roi.unavailable_reason(vid, entry.get("source_video"))
                                        or "the HCM database didn't answer: are you on the Salk network (on site, VPN or Tailscale)?")
        return {"camera": got.get("camera"), "source": got.get("source", {}), "set": set_fields,
                "rois": {k: entry.get(k) for k in hcm_roi.ROI_FIELDS},
                "recording_status": got.get("recording_status"), "checked": "recording_status" in got,
                "unavailable": unavailable}

    @app.post("/api/projects/{pid}/videos")
    def add_video(pid: str, body: NewVideo):
        p = _proj(pid)
        try:
            entry = p.add_video(body.video_path, body.slp_path)
        except ValueError as e:
            raise HTTPException(409, str(e))
        _link_source(p.video(entry["video_id"]))   # a re-ID clip: note its recording while its summary is beside it
        _clip_info_on_add(pid, p.video(entry["video_id"]))
        p.save()
        _prewarm_features(pid, [entry["video_id"]])   # start computing features immediately in the background
        return p.video(entry["video_id"])

    @app.post("/api/projects/{pid}/videos/upload")
    async def upload_video(pid: str, video: UploadFile = File(...), slp: UploadFile | None = File(None)):
        proj = _proj(pid)
        media = proj.path / "media"
        media.mkdir(exist_ok=True)
        vpath = media / (video.filename or "video.mp4")
        with open(vpath, "wb") as f:
            shutil.copyfileobj(video.file, f)
        spath = None
        if slp is not None and slp.filename:
            spath = media / slp.filename
            with open(spath, "wb") as f:
                shutil.copyfileobj(slp.file, f)
        try:
            entry = proj.add_video(str(vpath), str(spath) if spath else None)
            _link_source(proj.video(entry["video_id"]))   # found via the folder named inside the .slp
            _clip_info_on_add(pid, proj.video(entry["video_id"]))
            proj.save()
            _prewarm_features(pid, [entry["video_id"]])   # background feature compute right after upload
            return proj.video(entry["video_id"])
        except ValueError as e:
            if "already added" in str(e):   # re-loading the same file -> just reopen it
                existing = next((v for v in proj.videos if v["video_path"] == str(vpath)), None)
                if existing:
                    _prewarm_features(pid, [existing["video_id"]])   # warm in case its cache is stale/missing
                    return existing
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(400, f"could not register uploaded video: {e}")

    @app.post("/api/projects/{pid}/videos/{vid}/import")
    def import_annotations(pid: str, vid: str, body: ImportRequest):
        _video(pid, vid)
        try:
            return importer.import_csv(pid, vid, body.csv_path, body.behavior_col,
                                       body.start_col, body.end_col, body.units,
                                       body.coverage, body.neg_ratio)
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(400, str(e))

    @app.post("/api/projects/{pid}/videos/{vid}/import-events")
    def import_events(pid: str, vid: str, body: ImportEventsRequest):
        _video(pid, vid)
        try:
            return importer.import_event_annotator(pid, vid, body.json_path, body.track)
        except (ValueError, FileNotFoundError, KeyError) as e:
            raise HTTPException(400, str(e))

    @app.get("/api/projects/{pid}/videos/{vid}")
    def get_video(pid: str, vid: str):
        _video(pid, vid)
        return _meta(pid, vid)

    def _object_rois_meta(proj, entry: dict) -> list[dict]:
        names = {o["id"]: o["name"] for o in objects.project_objects(proj)}
        return [{"id": oid, "name": names.get(oid, oid), "points": pts}
                for oid, pts in (entry.get("object_rois") or {}).items()]

    @app.put("/api/projects/{pid}/videos/{vid}/object-rois")
    def set_object_rois(pid: str, vid: str, body: SetObjectRois):
        """Outline the arena objects on this clip (or on one of its camera views). On the clip's own
        video they change its features (per-clip feature hash), so the next Train recomputes them."""
        proj = _video(pid, vid)
        entry = proj.video(vid)
        if len(body.rois) > 50:
            raise HTTPException(400, "at most 50 objects per clip")
        clean = {}
        for name, pts in body.rois.items():
            name = " ".join(str(name).split())
            if not name or len(name) > 64:
                raise HTTPException(400, "an object name is 1-64 characters")
            if len(pts) < 3 or any(len(q) != 2 or not all(math.isfinite(float(v)) for v in q) for q in pts):
                raise HTTPException(400, f"{name}: an outline needs at least 3 finite [x, y] points")
            clean[name] = [[float(x), float(y)] for x, y in pts]
        if body.view:
            view = next((w for w in entry.get("views", []) if w["name"] == body.view), None)
            if view is None:
                raise HTTPException(404, f"no view {body.view!r}")
            if clean:
                view["object_rois"] = clean
            else:
                view.pop("object_rois", None)
            proj.save()
            return _meta(pid, vid)
        by_id = {}
        for name, pts in clean.items():
            objs = objects.project_objects(proj)
            o = next((o for o in objs if o["name"].lower() == name.lower() or o["id"] == name), None)
            if o is None:
                o = objects.add_object(proj, name)
            by_id[o["id"]] = pts
        if by_id:
            entry["object_rois"] = by_id
        else:
            entry.pop("object_rois", None)
        proj.save()
        return _meta(pid, vid)

    @app.post("/api/projects/{pid}/videos/{vid}/views")
    def add_view(pid: str, vid: str, body: NewView):
        """Add (or replace) another camera's view of this clip. For looking only: labels, features,
        training and HiDRA stay on the clip's own video and poses."""
        proj = _video(pid, vid)
        try:
            view = proj.add_view(vid, body.name, body.video_path, body.slp_path)
        except FileNotFoundError as e:
            raise HTTPException(404, f"not found: {e}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        vm.forget(pid, vid)               # a replaced view must not keep serving the old file
        return {"view": {k: view[k] for k in ("name", "width", "height", "has_poses")},
                "video": _meta(pid, vid)}

    @app.delete("/api/projects/{pid}/videos/{vid}/views/{name}")
    def remove_view(pid: str, vid: str, name: str):
        proj = _video(pid, vid)
        if not proj.remove_view(vid, name):
            raise HTTPException(404, f"no view {name!r}")
        vm.forget(pid, vid)
        return _meta(pid, vid)

    @app.get("/api/projects/{pid}/videos/{vid}/info")
    def get_clip_info(pid: str, vid: str):
        """This clip's age, genotype, cage ... as last fetched (clip_info.py), or, when no refresh has run
        yet, what its name and the clip planner's summary say (fetched_at None). Never asks the database."""
        entry = _video(pid, vid).video(vid)
        return entry.get("clip_info") or clip_info.compute(entry, None)

    @app.get("/api/projects/{pid}/clip-info")
    def list_clip_info(pid: str):
        """Every clip's clip info, for the GUI to pick up a refresh's results without re-reading the project."""
        p = _proj(pid)
        return {"videos": {v["video_id"]: v.get("clip_info") or clip_info.name_only(v) for v in p.videos}}

    @app.post("/api/projects/{pid}/clip-info/refresh")
    def refresh_clip_info(pid: str, body: dict = Body(default={})):
        """Fetch clip info again, from the HCM database when it answers, in a background job: {"videos": [...]
        or null for every clip, "missing_only": skip clips that already have it}. Only one runs per project:
        while one is running this returns it (already_running). job_id None when there was nothing to do.
        The job's result: how many clips were fetched, found in the database, not in it, and the first reason
        the database couldn't be read."""
        p = _proj(pid)
        vids = body.get("videos")
        if vids is not None:
            if not isinstance(vids, list):
                raise HTTPException(400, "videos must be a list of clip ids, or null for every clip")
            unknown = [v for v in vids if p.video(str(v)) is None]
            if unknown:
                raise HTTPException(404, f"not in this project: {', '.join(map(str, unknown[:5]))}")
            vids = [str(v) for v in vids]
        job, started = _clip_info_job(pid, vids, bool(body.get("missing_only")))
        if job is None:
            return {"job_id": None, "status": "done", "clips": 0, "already_running": False}
        return {"job_id": job.id, "status": job.status, "clips": job.meta.get("clips"),
                "already_running": not started}

    @app.delete("/api/projects/{pid}/videos/{vid}")
    def remove_video(pid: str, vid: str):
        """Remove a clip and its derived data (labels/features/predictions) from the project."""
        proj = _video(pid, vid)
        proj.remove_video(vid)            # deletes labels/features/predictions files + manifest entry
        labels.forget(pid, vid)           # evict cached label DataFrame
        vm.forget(pid, vid)               # evict cached video handle + frames
        return {"ok": True, "videos": [v["video_id"] for v in proj.videos]}

    # ---- features & jobs ----
    @app.post("/api/projects/{pid}/videos/{vid}/features")
    def compute_features(pid: str, vid: str):
        entry = _video(pid, vid).video(vid)
        if not entry.get("has_poses"):
            raise HTTPException(409, "video has no poses")
        if features.status(pid, vid)["status"] == "ready":
            return {"status": "ready"}
        job = _timed_job("features", pid, lambda p: features.compute(pid, vid, p),
                         {"pid": pid, "video_id": vid})
        return {"job_id": job.id, "status": "pending"}

    @app.get("/api/projects/{pid}/jobs/{jid}")
    def get_job(pid: str, jid: str):
        job = jobs.get(jid)
        if job is None:
            raise HTTPException(404, "job not found")
        return job.snapshot()

    @app.post("/api/projects/{pid}/jobs/{jid}/cancel")
    def cancel_job(pid: str, jid: str):
        """Stop a job (the GUI's ■ Stop): a queued one leaves the queue, a running one ends at its next
        step, and a HiDRA subprocess it runs is killed. Work it already finished stays: a Predict that
        wrote some behaviors' lanes keeps those."""
        job = jobs.cancel(jid)
        if job is None:
            raise HTTPException(404, "job not found")
        elog.log(pid, "job_cancel", job_id=jid, kind=job.kind)
        return job.snapshot()

    @app.get("/api/projects/{pid}/jobs/{jid}/events")
    def job_events(pid: str, jid: str):
        if jobs.get(jid) is None:
            raise HTTPException(404, "job not found")
        def gen():
            for ev in jobs.stream(jid):
                yield f"data: {json.dumps(ev)}\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---- training + prediction (the human-in-the-loop) ----
    @app.post("/api/projects/{pid}/behaviors/{bid}/train")
    def train_behavior(pid: str, bid: int, predict_videos: str | None = None,
                       ft_smoke: bool = False, ft_configs: str | None = None,
                       ft_steps: int = 8000, ft_mode: str = "head",
                       ft_reviewed_only: bool | None = None, ft_train_on: str | None = None):
        """Fit this behavior's model, then apply it. `predict_videos` scopes that second step:
        omitted = every clip in the project (what the UI wants, so its timeline refreshes);
        empty (`?predict_videos=`) = train only, no prediction; a comma-separated list of video_ids =
        just those. Worth scoping — on a project with many or long clips the sweep costs far more than
        the fit itself.

        `ft_smoke`/`ft_configs` apply only to a HiDRA-bound behavior's fine-tune: `?ft_smoke=true`
        runs HiDRA's short dry run (prepare + a no-checkpoint train) to verify the wiring in minutes,
        and `?ft_configs=15fps_5bp` restricts the real run to a config subset (for testing — Predict
        needs all five). `ft_mode` picks what the fine-tune retrains, per run: `head` (default) only
        the linear head, on cached features -- HiDRA's own default, and fast enough for an
        annotation round; `?ft_mode=tail` also retrains the per-lab tail + lab embedding (the
        LABTAIL adaptation: stronger, but every step re-runs the tail, so many times slower);
        `?ft_mode=embedding` the lab embedding + head. `ft_steps` caps the per-config training
        steps: default 8000, HiDRA's own default, and where a head-only sweep found F1 plateaus;
        `?ft_steps=2000` gives a shorter round, and `?ft_steps=0` defers to whatever HiDRA's
        default is. `?ft_train_on=all|window|reviewed` overrides which frames this run learns from
        (`?ft_reviewed_only=true` is the older spelling of `reviewed`). The `ft_*` options are
        ignored by this project's own model path."""
        _behavior(pid, bid)
        if ft_mode not in hidra.FINETUNE_MODES:
            raise HTTPException(400, f"ft_mode must be one of {', '.join(hidra.FINETUNE_MODES)}")
        steps = ft_steps or None
        scope = None if predict_videos is None else [s for s in (x.strip() for x in predict_videos.split(",")) if s]

        beh = next((b for b in store.get(pid).behaviors if b["id"] == bid), {})
        if beh.get("hidra", {}).get("action"):
            cfgs = [c.strip() for c in ft_configs.split(",") if c.strip()] if ft_configs else None
            def hjob(progress):
                # Like the native path: fit, then apply the fresh weights to the clips `predict_videos`
                # names — otherwise the timeline keeps showing the previous (often zero-shot) head's
                # lane right after a fine-tune and nothing on screen reflects it. Smoke runs write no
                # checkpoint, and a subset of configs cannot predict (Predict needs all five). Both
                # steps hold the HiDRA lock, so a queued Predict can't run between fit and apply.
                apply = not ft_smoke and not cfgs and scope != []
                with _hidra_exclusive(progress, "fine-tuning"):
                    r = _hidra_train(pid, bid, beh, (lambda p, m: progress(int(p * 0.8), m)) if apply else progress,
                                     smoke=ft_smoke, configs=cfgs, steps=steps, mode=ft_mode,
                                     train_on_override=ft_train_on or (
                                         None if ft_reviewed_only is None
                                         else "reviewed" if ft_reviewed_only else "all"))
                    if not apply or not r.get("weights"):
                        return r
                    proj = store.get(pid)
                    live = next((b for b in proj.behaviors if b["id"] == bid), None)
                    if live is None:                         # deleted while it was fine-tuning
                        r["predict"] = {"videos": [], "skipped": [], "note": "behavior deleted during fine-tune"}
                        return r
                    targets = scope if scope is not None else [v["video_id"] for v in proj.videos if v.get("slp_path")]
                    done, skipped = [], []
                    for i, v in enumerate(targets):
                        lo, span = 80 + int(20 * i / len(targets)), max(1, int(20 / len(targets)))
                        try:
                            _hidra_predict(pid, v, [live], lambda p, m, lo=lo, span=span: progress(lo + int(p * span / 100), f"applying fine-tune: {m}"))
                            done.append(v)
                        except JobCancelled:                 # ■ Stop while applying: the fine-tune is kept,
                            r["predict"] = {"videos": done, "skipped": skipped, "stopped": True}   # the rest
                            return r                         # of the clips keep the previous lane
                        except Exception as e:               # never fail a finished fine-tune over the apply step
                            skipped.append({"video_id": v, "error": str(e)[:300]})
                    r["predict"] = {"videos": done, "skipped": skipped}
                    return r
            # Through _timed_job like the native path, not jobs.start directly: a Train is what CLOSES
            # a round in the annotation event log (events.py), so a fine-tune that skipped the log
            # would leave the behavior's rounds open forever -- one endless round, no per-round split,
            # no compute time. A HiDRA-bound behavior is still a behavior being annotated.
            j = _timed_job("train", pid, hjob, {"pid": pid, "behavior_id": bid, "hidra": True},
                           _hidra_train_summary)
            return {"job_id": j.id}

        def job(progress):
            r = trainer.train(pid, bid, lambda p, m: progress(int(p * 0.7), m))
            step = lambda p, m: progress(70 + int(p * 0.3), m)
            try:
                if scope is None:
                    r["predict"] = predictor.predict_behavior(pid, bid, step)
                elif scope:
                    r["predict"] = predictor.predict_behavior(pid, bid, step, videos=scope)
                else:
                    r["predict"] = {"videos": [], "skipped": [], "note": "no prediction — predict_videos was empty"}
            except JobCancelled:              # ■ Stop while re-predicting: the new model is already saved and
                r["predict"] = {"videos": [], "skipped": [], "stopped": True}   # kept; clips not reached
            return r                          # keep the previous model's lane (flagged as older)

        j = _timed_job("train", pid, job, {"pid": pid, "behavior_id": bid}, _train_summary)
        return {"job_id": j.id}

    @app.get("/api/projects/{pid}/behaviors/{bid}/model")
    def get_model(pid: str, bid: int):
        _behavior(pid, bid)
        meta = trainer.model_meta(pid, bid)
        if meta is None:
            raise HTTPException(404, "no trained model")
        return meta

    @app.get("/api/projects/{pid}/behaviors/{bid}/history")
    def get_history(pid: str, bid: int):
        _behavior(pid, bid)
        return {"history": trainer.history(pid, bid), "meta": trainer.model_meta(pid, bid)}

    @app.get("/api/projects/{pid}/behaviors/{bid}/feature-diff")
    def get_feature_diff(pid: str, bid: int, top_n: int = 12):
        """Per-feature positive-vs-negative separation (AUC + histograms) for this behavior."""
        _behavior(pid, bid)
        return trainer.feature_diff(pid, bid, top_n=top_n)

    @app.get("/api/projects/{pid}/behaviors/{bid}/training-data")
    def get_training_data(pid: str, bid: int):
        """What the NEXT Train of this behavior will learn from, per clip x track -- the bouts it
        sends and, for a HiDRA fine-tune, how many frames will train as Not-happening without ever
        having been reviewed (see trainpreview). Read-only and unlogged."""
        _behavior(pid, bid)
        return trainpreview.preview(store, labels, predictor, features, pid, bid)

    @app.get("/api/projects/{pid}/behaviors/{bid}/trainset")
    def get_trainset(pid: str, bid: int):
        """Frozen provenance of the current model — which videos/tracks/bouts it was trained on."""
        proj = _behavior(pid, bid)
        ts = trainer.trainset(pid, bid)
        if ts is not None:
            return ts
        # A model trained before per-bout provenance existed has meta.json but no trainset.json.
        # It still predicts fine — degrade gracefully to the video list + totals meta.json does have,
        # marked `stale` so the UI can say "retrain to record per-bout detail" instead of "no model".
        meta = trainer.model_meta(pid, bid)
        if meta is None:
            raise HTTPException(404, "no trained model")
        return {
            "version": meta.get("version"), "trained_at": meta.get("trained_at"),
            "n_videos": len(meta.get("videos_used", [])),
            "n_pos": meta.get("n_pos", 0), "n_neg": meta.get("n_neg", 0),
            "n_pos_bouts": meta.get("n_pos_bouts", 0), "n_neg_bouts": meta.get("n_neg_bouts", 0),
            "videos": [{"video_id": v, "name": Path(str((proj.video(v) or {}).get("video_path", ""))).name or v,
                        "pos_bouts": None, "neg_bouts": None, "pos_frames": None, "neg_frames": None, "tracks": []}
                       for v in meta.get("videos_used", [])],
            "bouts": [], "stale": True,
        }

    # ------------------------------------------------------------------------------------------
    # HiDRA: pretrained heads as an alternative to this project's own models
    # ------------------------------------------------------------------------------------------
    def _hidra_predict(pid: str, vid: str, behaviors: list[dict], progress, model: dict | None = None) -> dict:
        """Run each bound head over one video and write predictions/<vid>/<bid>.npy.

        Writing the same artifact the project's own predictor writes is the whole integration: the
        timeline, candidate queue and review keys never learn where a lane came from.

        Every run also keeps that model's RAW scores in predictions/<vid>/<bid>.models/ for the model
        comparison. `model` = {"weights": template-or-None, "run_id": ...} scores a specific model
        (the zero-shot baseline, an earlier fine-tune) INSTEAD of the bound one and touches only that
        store — the timeline's lane, sidecar and review queue are left exactly as they were."""
        active = model is None
        proj = store.get(pid)
        entry = proj.video(vid)
        slp = entry.get("slp_path")
        if not slp:
            raise RuntimeError(f"{vid} has no tracking file")

        header = poseio.read_header(slp)
        poses = poseio.read_poses(slp, n_frames_hint=entry.get("n_frames"), header=header)
        if poses is None:
            import sleap_io as sio
            poses = sio.load_slp(slp).numpy(return_confidence=True)
        # A .slp often covers a longer recording than the clip the project holds (this project's
        # tracking spans 54k frames for a 10.8k-frame clip). Trim to the clip: predicting past its
        # end costs proportionally more CPU and would misalign the lanes against the timeline.
        n_frames = int(entry.get("n_frames") or poses.shape[0])
        if poses.shape[0] > n_frames:
            poses = poses[:n_frames]
        n_frames, n_animals = poses.shape[0], poses.shape[1]

        # fps and scale are inputs to the model, not cosmetics: HiDRA's features are in cm and
        # seconds. A container's declared fps can disagree with the rig's true rate (ours declares
        # 30 for 50 fps video), so the project's recorded value wins and is reported back.
        fps = float(entry.get("fps") or 30.0)
        ppc, ppc_src = _effective_ppc(proj, entry)
        if ppc is None:
            raise RuntimeError(_no_scale_message(entry, "this video"))

        # Short dir key: the full clip name (~85 chars) appears twice in HiDRA's nested
        # _work/custom_tracking/<lab>/<clip>.parquet tree, which blows past Windows' 260-char path
        # limit and makes predict fail with a bare "can't open file". Hash it to keep paths short.
        import hashlib
        vkey = hashlib.sha1(str(vid).encode("utf-8")).hexdigest()[:10]
        work = proj.path / "hidra" / vkey / "_work"
        stem = Path(str(entry.get("video_path") or vid)).stem or vid
        progress(3, "exporting tracking")
        exported = hidra.export_tracking(poses, header.node_names, fps, ppc, stem, work)

        done = []
        for i, b in enumerate(behaviors):
            h = b["hidra"]
            lo = 5 + int(90 * i / max(len(behaviors), 1))
            span = int(90 / max(len(behaviors), 1))
            from .predict import weights_mtime, write_pred_meta, store_model_pred, ft_model_key
            weights = h.get("weights") if active else model.get("weights")
            run_id = h.get("run_id") if active else model.get("run_id")
            wm = weights_mtime(weights)
            used = weights if wm else None                   # infer falls back to zero-shot when checkpoints are gone
            collapse = h.get("collapse", "scene")
            model_key = ft_model_key(run_id) if used else "zs"
            # a comparison run gets its own output dir so it never overwrites the active model's raw table
            out = proj.path / "hidra" / vkey / (f"{h['lab']}__{h['action']}" + ("" if active else f"__{model_key}"))
            fp = hidra.infer(work, out, h["lab"], h["action"], fps, ppc, weights,
                             lambda p, m, lo=lo, span=span: progress(lo + int(p * span / 100), m))
            raw = hidra.to_lanes(fp, h["lab"], h["action"], collapse, n_frames, n_animals, None)
            store_model_pred(proj.path, vid, b["id"], f"{model_key}__{collapse}", raw,
                             {"engine": "hidra", "kind": "finetune" if used else "zeroshot", "run_id": run_id if used else None,
                              "lab": h["lab"], "action": h["action"], "collapse": collapse, "weights": used,
                              "weights_mtime": wm})
            if not active:
                done.append({"behavior_id": b["id"], "model_key": model_key, "collapse": collapse, "frames": n_frames})
                continue
            lanes = hidra.by_rate(raw, float(h.get("rate", 0.15)))[0]   # == to_lanes(..., rate): one parquet read
            dest = proj.path / "predictions" / vid / f"{b['id']}.npy"
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.save(dest, lanes)
            # record WHICH weights made this lane, so the GUI can say zero-shot vs fine-tuned and flag it
            # stale after a later fine-tune (see Predictor.provenance). Record what infer actually
            # LOADED: with the checkpoints gone it falls back to the zero-shot head, so a bound template
            # with no files is recorded as None, not as "fine-tuned".
            write_pred_meta(dest, {"engine": "hidra", "lab": h["lab"], "action": h["action"],
                                   "collapse": collapse, "rate": h.get("rate", 0.15),
                                   "weights": used, "weights_mtime": wm, "run_id": run_id if used else None})
            # DIRECTED head: also save WHO each subject was pointed at, parallel to the lanes, so the
            # review queue can propose an actor->target pair (Stage 2). The lane collapses over targets;
            # this keeps the argmax recipient. Non-directed heads write no target file (candidates plain).
            tgt_written = False
            if h.get("collapse", "scene") == "directed":
                try:
                    tgrid = hidra.directed_targets(fp, h["lab"], h["action"], n_frames, n_animals)
                    np.save(proj.path / "predictions" / vid / f"{b['id']}.target.npy", tgrid)
                    tgt_written = True
                except Exception:                            # a target grid is a nicety; never fail predict over it
                    pass
            done.append({"behavior_id": b["id"], "name": b.get("name"), "directed_targets": tgt_written,
                         "lab": h["lab"], "action": h["action"],
                         "collapse": h.get("collapse", "scene"), "rate": h.get("rate", 0.15),
                         "finetuned": bool(h.get("weights")),
                         "above_cut": int((lanes >= 0.6).sum()), "frames": n_frames})
        progress(100, "done")
        return {"behaviors": done, "fps": fps, "pix_per_cm": ppc, "pix_per_cm_source": ppc_src, "export": exported}

    FINETUNES_KEPT = 3     # fine-tunes whose checkpoints (~135 MB each) stay on disk per behavior

    def _prune_finetunes(beh: dict, head_root: Path, keep: int) -> None:
        """Delete the checkpoints of all but the newest `keep` fine-tunes of this head. Their
        run.json, bouts.csv and stored predictions stay, so they remain in the model comparison —
        they just can't be re-run. Never touches the run the behavior is currently bound to."""
        import shutil as _sh
        h = beh.get("hidra") or {}
        mine = [r for r in beh.get("hidra_runs", []) if (r.get("lab"), r.get("action")) == (h.get("lab"), h.get("action"))]
        for r in sorted(mine, key=lambda r: r.get("created_at", ""))[:-keep] if keep > 0 else mine:
            if not r.get("models_kept") or r.get("run_id") == h.get("run_id"):
                continue
            _sh.rmtree(head_root / r["run_id"] / "models", ignore_errors=True)
            r["models_kept"] = False
            rj = head_root / r["run_id"] / "run.json"
            if rj.exists():
                rj.write_text(json.dumps(r, indent=2))

    def _hidra_train(pid: str, bid: int, beh: dict, progress,
                     smoke: bool = False, configs: list[str] | None = None,
                     steps: int | None = None, mode: str = "head",
                     train_on_override: str | None = None) -> dict:
        """Fine-tune a bound head on this project's reviewed labels, via HiDRA's PyTorch fine-tuner
        (finetune.py prepare/train — the old single-shot LABTAIL CLI is gone).

        `smoke` runs HiDRA's short dry run (full prepare + a ~600-step train that writes no
        checkpoint) to prove the data + environment are wired up in minutes; `configs` restricts the
        real run to a subset of the five (Predict needs all five, so a subset is for testing only).
        `steps` caps the per-config training steps (see `hidra.finetune`); `None` keeps HiDRA's
        8000-step default.

        The new fine-tuner stages the tracking parquets AND a positives-only bout CSV, then warm-
        starts the adopted head and adapts it (`mode` 'head' by default — only the linear head;
        'tail' also adapts the lab tail + embedding, the LABTAIL analogue). The mode is chosen per
        run, never inherited from the behavior's `finetune_mode`, which only records how the current
        weights were trained: inheriting it would let one experiment in another mode silently switch
        every later round of that behavior. Every non-bout frame of a staged video is a NEGATIVE,
        so only videos with reviewed positives for this behavior are staged; the caller must have
        reviewed them exhaustively (see hidra.export_bouts). The resulting per-config checkpoints are recorded
        on the behavior as `weights`, so the next Predict loads the adapted head automatically.

        Which frames it learns from is the behavior's `train_on` (or `train_on_override`):
          all       every frame of each staged clip. Unlabeled frames are negatives.
          window    every frame inside each clip's social window, unlabeled ones as negatives.
                    Frames outside the window are left out.
          reviewed  only the spans you answered yes or no. A frame you never reviewed is then
                    neither a positive nor a negative, so a clip with only rejected candidates
                    is worth staging too.
        The last two pass a mask to HiDRA (`prepare --reviewed`).

        The run writes manifest.json and HiDRA's full log (hidra_log.txt) next to its checkpoints:
        which frames it trained on, every clip it used or skipped and why, and which HiDRA ran."""
        rt = hidra.runtime()
        if not rt["can_infer"]:
            raise RuntimeError(rt["why"])
        if not rt.get("has_package") and not (Path(rt["home"]) / "finetune.py").exists():
            raise RuntimeError(
                f"the hidra package is not importable and there is no finetune.py under {rt['home']} "
                "— install HiDRA (uv pip install 'hidra[torch]') or update the checkout to current main.")

        h = beh["hidra"]
        proj = store.get(pid)
        on = train_on_override or hidra.train_on(h)
        if on not in hidra.TRAIN_ON:
            raise RuntimeError(f"train_on must be one of {sorted(hidra.TRAIN_ON)}, not {on!r}")
        # Each fine-tune gets its OWN directory (…/_finetune/<lab>__<action>/<run_id>/), so a new run
        # never destroys the previous one's checkpoints and bout list: they are what the model
        # comparison scores, and a failed run must leave the working model intact. (A fresh dir per
        # run also sidesteps the old Windows "[WinError 32] file in use" on a reused staging dir.)
        # Smoke runs write no checkpoint and reuse one "smoke" dir.
        import shutil as _shutil
        from datetime import datetime as _dt, timezone as _tz
        head_root = proj.path / "hidra" / "_finetune" / f"{h['lab']}__{h['action']}"
        run_id = "smoke" if smoke else "ft-" + _dt.now(_tz.utc).strftime("%Y%m%d-%H%M%S")
        data_root = head_root / run_id
        _shutil.rmtree(data_root, ignore_errors=True)
        tracking = data_root / "tracking"
        tracking.mkdir(parents=True, exist_ok=True)
        ok = False
        try:
            r = _hidra_train_staged(pid, bid, beh, h, proj, rt, data_root, tracking, run_id, head_root,
                                    progress, smoke, configs, steps, mode, on)
            ok = not smoke and bool(r.get("weights"))
            return r
        except JobCancelled:
            mf = data_root / "manifest.json"          # the record a stopped run leaves says it was stopped
            if mf.exists():
                try:
                    m = json.loads(mf.read_text())
                    m["stopped"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    mf.write_text(json.dumps(m, indent=1))
                except (OSError, ValueError):
                    pass
            raise
        finally:
            # Bulky intermediates go; bouts.csv, run.json, manifest.json and hidra_log.txt stay, so even
            # a failed or smoke run leaves a record of what it trained on. Only a run that wrote a
            # checkpoint keeps models/. A dir with nothing worth keeping is removed outright.
            for junk in ("_work", "staged", "tracking") + (() if ok else ("models",)):
                _shutil.rmtree(data_root / junk, ignore_errors=True)
            if not any((data_root / f).exists() for f in ("manifest.json", "hidra_log.txt", "models")):
                _shutil.rmtree(data_root, ignore_errors=True)

    def _hidra_train_staged(pid, bid, beh, h, proj, rt, data_root, tracking, run_id, head_root,
                            progress, smoke, configs, steps, mode, on) -> dict:
        """The body of _hidra_train once its per-run directory exists (split out so the caller can
        clean that directory up however this ends)."""
        from datetime import datetime as _dt, timezone as _tz
        reviewed_only = on == "reviewed"
        started = time.strftime("%Y-%m-%d %H:%M:%S")

        # Stage the tracking parquet for every video that has a reviewed POSITIVE for this behavior
        # (or, reviewed-frames-only, any reviewed frame). Reading the poses here also gives n_animals
        # per video, which export_bouts needs to reconstruct the partner of a directed head (the
        # per-lane labels do not record it).
        progress(3, f"staging tracking for {h['action']}")
        n_by: dict[str, int] = {}
        meta_rows: list[tuple] = []
        used: list[dict] = []
        skipped: list[dict] = []
        for v in proj.videos:
            vid = v["video_id"]
            if v.get("role") == "test":                  # held-out test clip: not even as implicit negatives
                skipped.append({"video_id": vid, "video_path": v.get("video_path"),
                                "reason": "held-out test clip"})
                continue
            try:
                df = labels.rows_for_behavior(pid, vid, bid)
            except (KeyError, FileNotFoundError):
                df = None
            if df is None or df.empty:
                skipped.append({"video_id": vid, "video_path": v.get("video_path"),
                                "reason": "no labels for this behavior"})
                continue
            runs = [run for t in {int(x) for x in df["track"].unique()}
                    for run in labels.get_runs(pid, vid, t, bid).get(bid, [])]
            n_pos = sum(int(r[1]) - int(r[0]) for r in runs if int(r[2]) == 1)
            n_neg = sum(int(r[1]) - int(r[0]) for r in runs if int(r[2]) == 0)
            if not n_pos and not (reviewed_only and n_neg):
                skipped.append({"video_id": vid, "video_path": v.get("video_path"),
                                "reason": "no positive labels"})
                continue
            entry = proj.video(vid)
            slp = entry.get("slp_path")
            if not slp:
                skipped.append({"video_id": vid, "video_path": v.get("video_path"),
                                "reason": "no tracking file"})
                continue
            header = poseio.read_header(slp)
            poses = poseio.read_poses(slp, n_frames_hint=entry.get("n_frames"), header=header)
            if poses is None:
                import sleap_io as sio
                poses = sio.load_slp(slp).numpy(return_confidence=True)
            n_frames = int(entry.get("n_frames") or poses.shape[0])
            if poses.shape[0] > n_frames:
                poses = poses[:n_frames]
            n_by[vid] = int(poses.shape[1])
            fps = float(entry.get("fps") or 30.0)
            ppc, _ = _effective_ppc(proj, entry)
            if ppc is None:
                raise RuntimeError(_no_scale_message(entry, vid))
            stem = hidra.staged_stem(vid, entry.get("video_path"))   # must match export_bouts's `file` column
            hidra.export_tracking(poses, header.node_names, fps, ppc, stem, tracking)
            meta_rows.append((f"{stem}.parquet", fps, ppc))
            used.append({"video_id": vid, "video_path": entry.get("video_path"), "slp_path": slp,
                         "staged_as": f"{stem}.parquet", "positive_frames": n_pos,
                         "negative_frames": n_neg, "fps": fps, "pix_per_cm": ppc})

        if not meta_rows:
            raise RuntimeError("no reviewed labels for this behavior yet — review some of the "
                               "head's proposals first, then train")

        # export_tracking rewrites metadata.csv on every call, so it ends up holding only the last
        # video. Write one combined table (per-file fps/pix_per_cm) so `prepare` reads them all.
        import csv as _csv
        with (tracking / "metadata.csv").open("w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["file", "fps", "pix_per_cm"])
            w.writerows(meta_rows)

        progress(12, "collecting reviewed bouts")
        staged_ids = {c["video_id"] for c in used}
        ann = hidra.export_bouts(store, labels, pid, bid, h, data_root / "bouts.csv", n_by,
                                 only=staged_ids)
        reviewed_csv, rev = None, {}
        if on != "all":
            reviewed_csv = data_root / "reviewed.csv"
            export = hidra.export_reviewed if on == "reviewed" else hidra.export_window
            rev = export(store, labels, pid, bid, h, reviewed_csv, n_by, only=staged_ids)
        if ann["bouts"] == 0:
            if ann.get("directed_ambiguous"):
                raise RuntimeError(
                    f"'{h['action']}' is a directed (social) behavior and these clips have more than "
                    "two tracked animals, so the labeler cannot tell which animal each bout is aimed "
                    "at — HiDRA fine-tune needs (agent→target) pairs it can't reconstruct from "
                    "per-track labels. Fine-tune a self-directed behavior (e.g. jump-down) instead; "
                    "use this one zero-shot (Predict + review).")
            raise RuntimeError("no reviewed labels for this behavior yet — review some of the "
                               "head's proposals first, then train")

        tag = "".join(c if c.isalnum() else "_" for c in f"{proj.pid}_{bid}_{h['action']}")[:48]
        # What this run trains on, written before it starts so even a failed run leaves a record.
        manifest = {"run_id": run_id, "started": started, "project": pid, "behavior_id": bid,
                    "behavior": beh.get("name"), "lab": h["lab"], "action": h["action"],
                    "mode": mode, "steps": steps, "smoke": smoke, "configs": configs,
                    "train_on": on, "reviewed_only": reviewed_only,
                    "trained_clips": used, "skipped_clips": skipped,
                    "positive_bouts": ann["bouts"], "reviewed_spans": rev.get("spans"),
                    "hidra": _hidra_version(rt),
                    "note": "HiDRA keeps about 15% of the staged clips out of each of its 5 models "
                            "for validation. The [LABTAIL] lines in hidra_log.txt say which."}
        (data_root / "manifest.json").write_text(json.dumps(manifest, indent=1))

        label = "smoke test" if smoke else "fine-tuning"
        what = hidra.TRAIN_ON[on]
        progress(15, f"{label} {h['action']} on {ann['bouts']} bouts, {what} ({rt['backend']}, {mode})")
        r = hidra.finetune(rt, h, tracking, data_root / "bouts.csv", data_root, tag, ann,
                           mode=mode, configs=configs, smoke=smoke, steps=steps,
                           progress=lambda p, m: progress(15 + int(p * 0.85), m),
                           reviewed_csv=reviewed_csv)
        raise_if_cancelled()                  # ■ Stop as it finished: keep the working model, bind nothing

        # Record the fine-tuned checkpoints on the behavior so the next Predict loads them (infer
        # passes h["weights"] through to predict.py --weights), plus which frames they were trained
        # on and a per-run record for the model comparison. Re-fetch the live behavior off the
        # project before saving, rather than trusting the dict handed in. A smoke run writes no
        # checkpoint, so it records nothing — a later real Predict must not load a path that is not there.
        if not smoke and r.get("weights"):
            manifest.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), weights=r["weights"])
            (data_root / "manifest.json").write_text(json.dumps(manifest, indent=1))
            run = {"run_id": run_id, "created_at": _dt.now(_tz.utc).isoformat(timespec="seconds"),
                   "lab": h["lab"], "action": h["action"], "mode": mode, "steps": steps,
                   "configs": configs, "train_on": on, "bouts": ann.get("bouts"), "spans": ann.get("spans"),
                   "trained_videos": sorted(n_by), "weights": r["weights"], "models_kept": True,
                   "backend": r.get("backend")}
            (data_root / "run.json").write_text(json.dumps(run, indent=2))
            live = next((b for b in proj.behaviors if b["id"] == bid), None)
            if live is not None:
                live.setdefault("hidra", {})["weights"] = r["weights"]
                live["hidra"]["finetune_mode"] = mode
                live["hidra"]["weights_reviewed_only"] = reviewed_only
                live["hidra"]["weights_train_on"] = on
                live["hidra"]["weights_manifest"] = str(data_root / "manifest.json")
                live["hidra"]["run_id"] = run_id
                live.setdefault("hidra_runs", []).append(run)
                _prune_finetunes(live, head_root, keep=FINETUNES_KEPT)
                proj.save()
            r["run_id"] = run_id
        r.update(train_on=on, reviewed_only=reviewed_only, clips=[c["video_id"] for c in used],
                 manifest=str(data_root / "manifest.json"))
        if ann.get("directed_ambiguous"):
            r["directed_ambiguous"] = ann["directed_ambiguous"]
        return r

    def _hidra_version(rt: dict) -> dict:
        """Which HiDRA ran, for the run manifest. Its folder, git commit and branch, plus whether it
        had local changes (the reviewed-frames patch is one). Best effort, never fails a run."""
        import subprocess
        out = {"home": rt.get("home")}
        for key, args in (("commit", ["rev-parse", "HEAD"]), ("branch", ["rev-parse", "--abbrev-ref", "HEAD"]),
                          ("local_changes", ["status", "--porcelain", "--untracked-files=no"])):
            try:
                res = subprocess.run(["git", "-C", str(rt.get("home")), *args], capture_output=True,
                                     text=True, timeout=10)
                out[key] = res.stdout.strip() if key != "local_changes" else bool(res.stdout.strip())
            except (subprocess.SubprocessError, OSError):
                out[key] = None
        return out

    @app.post("/api/projects/{pid}/videos/{vid}/predict")
    def predict_video(pid: str, vid: str):
        """Apply already-trained behavior models to one video (e.g. a newly loaded clip) without retraining."""
        proj = _video(pid, vid)
        entry = proj.video(vid)
        if not entry.get("has_poses"):
            raise HTTPException(409, "video has no tracking — load a .slp first")

        # Behaviors bound to a HiDRA head are answered by that head; the rest by this project's own
        # trained models. Both write predictions/<vid>/<bid>.npy, so everything downstream — the
        # timeline, the candidate queue, the review keys — is identical either way.
        bound = [b for b in proj.behaviors if b.get("hidra", {}).get("action")]
        if not bound and not predictor.trained_behaviors(pid):
            raise HTTPException(409, "nothing to predict with — pick a HiDRA classifier for a "
                                     "behavior, or train one of this project's own models first")

        def job(progress):
            out = {}
            if bound:
                with _hidra_exclusive(progress, "predicting"):
                    out["hidra"] = _hidra_predict(pid, vid, bound,
                                                  lambda p, m: progress(int(p * (70 if predictor.trained_behaviors(pid) else 100) / 100), m))
            if predictor.trained_behaviors(pid):
                base = 70 if bound else 0
                span = 30 if bound else 100
                if features.status(pid, vid)["status"] != "ready":
                    features.compute(pid, vid, lambda p, m: progress(base + int(p * span * 0.6 / 100), f"features: {m}"))
                out["own"] = predictor.predict_video(
                    pid, vid, lambda p, m: progress(base + int(span * 0.6) + int(p * span * 0.4 / 100), m))
            return out

        j = _timed_job("predict", pid, job, {"pid": pid, "video_id": vid},
                       lambda r: {"n_behaviors": len(r.get("behaviors") or []),
                                  "n_skipped": len(r.get("skipped") or [])})
        return {"job_id": j.id}

    @app.get("/api/projects/{pid}/predict/{vid}")
    def get_predict(pid: str, vid: str, behavior: int, track: int = 0):
        _video(pid, vid)
        proba = predictor.get_proba(pid, vid, behavior, track)
        if proba is None:
            raise HTTPException(404, "no predictions")
        blob = proba.astype("<f4").tobytes()
        try:
            prov = predictor.provenance(pid, vid, behavior) or {}
        except Exception:                                   # a label about the lane must never block the lane
            prov = {}
        return Response(content=blob, media_type="application/octet-stream",
                        headers={"X-Shape": str(len(proba)), "Cache-Control": "no-cache",
                                 "X-Pred-Model": json.dumps(prov)})   # ASCII-safe: json.dumps escapes non-ASCII

    @app.get("/api/projects/{pid}/behaviors/{bid}/candidates/{vid}")
    def get_candidates(pid: str, vid: str, bid: int, track: int = 0, n: int = 12, mode: str = "new",
                       order: str = "uncertain"):
        _behavior(pid, bid)
        _video(pid, vid)
        if order not in CANDIDATE_ORDERS:
            raise HTTPException(400, f"order must be one of {', '.join(CANDIDATE_ORDERS)}")
        return predictor.candidates(pid, vid, bid, track, n, mode, order)

    @app.get("/api/projects/{pid}/behaviors/{bid}/remaining/{vid}")
    def get_remaining(pid: str, vid: str, bid: int):
        """How many 'new' candidates each animal's queue still holds on this clip:
        {video_id, behavior_id, tracks: {"0": n, ...}, total, mode: "new"}. The review queue serves
        a batch (10) at a time, so an exhausted batch is not an empty queue; this is the number that says
        whether a clip x behavior x animal is done. Read-only and unlogged, so the GUI can refresh it
        after every decision."""
        _behavior(pid, bid)
        _video(pid, vid)
        return predictor.remaining(pid, vid, bid)

    @app.post("/api/projects/{pid}/behaviors/{bid}/reviewed")
    def set_reviewed(pid: str, bid: int, body: ReviewedBout):
        """Mark (or un-mark) a bout as reviewed-for-mislabels, so it drops out of the mislabel queue
        and appears in the 'Reviewed' tab. Persisted per behavior."""
        _behavior(pid, bid)
        if body.action == "remove":
            return predictor.unmark_reviewed(pid, bid, body.vid, body.track, body.start, body.end)
        return predictor.mark_reviewed(pid, bid, body.vid, body.track, body.start, body.end,
                                       body.label_value, "reviewed")

    _SRC_MISSING = "video/pose source file missing on disk (moved, deleted, or an ephemeral scratch dir was cleaned up) — playback unavailable for this clip; labels/features/model are unaffected"

    @app.get("/api/projects/{pid}/skeleton/{vid}")
    def get_skeleton(pid: str, vid: str, view: str | None = None):
        try:
            return vm.skeleton(pid, vid, view)
        except KeyError:
            raise HTTPException(404, "video not found")
        except FileNotFoundError:
            raise HTTPException(404, _SRC_MISSING)

    @app.get("/api/projects/{pid}/features/{vid}/series")
    def feature_series(pid: str, vid: str, track: int = 0):
        proj = _video(pid, vid)
        try:
            ov = vm._get(pid, vid)
        except FileNotFoundError:
            raise HTTPException(404, _SRC_MISSING)
        pose = ov.poses()                                    # (F, T, N, 3)
        nodes = ov.node_names
        roles = proj.manifest.get("skeleton_roles", {})
        series = quick_series(pose, nodes, float(vm.meta(pid, vid)["fps"]), roles)
        F, T = pose.shape[0], pose.shape[1]
        t = max(0, min(T - 1, track))
        names = list(series)
        blob = b"".join(series[n][:, t].astype("<f4").tobytes() for n in names)
        return Response(content=blob, media_type="application/octet-stream",
                        headers={"X-Series": ",".join(names), "X-Frames": str(F),
                                 "Cache-Control": "no-cache"})

    @app.get("/api/projects/{pid}/poses/{vid}")
    def get_poses(pid: str, vid: str, view: str | None = None):
        try:
            shape, blob = vm.poses_blob(pid, vid, view)
        except KeyError:
            raise HTTPException(404, "video not found")
        except FileNotFoundError:
            raise HTTPException(404, _SRC_MISSING)
        headers = {"X-Pose-Shape": ",".join(map(str, shape)), "Cache-Control": "no-cache"}
        return Response(content=blob, media_type="application/octet-stream", headers=headers)

    @app.get("/api/projects/{pid}/frame/{vid}/{idx}.jpg")
    def get_frame(pid: str, vid: str, idx: int, gray: int = 1, view: str | None = None):
        try:
            data = vm.frame_jpeg(pid, vid, idx, gray=bool(gray), view=view)
        except KeyError:
            raise HTTPException(404, "video not found")
        except IndexError:
            raise HTTPException(404, "frame out of range")
        except FileNotFoundError:
            raise HTTPException(404, _SRC_MISSING)
        return Response(content=data, media_type="image/jpeg", headers=_IMMUTABLE)

    @app.get("/api/projects/{pid}/video/{vid}/stream.mp4")
    def stream_video(pid: str, vid: str, view: str | None = None):
        proj = _video(pid, vid)
        entry = proj.video(vid)
        if view:
            try:
                path = vm.view_entry(pid, vid, view)["video_path"]
            except KeyError:
                raise HTTPException(404, f"no view {view!r}")
        else:
            path = entry.get("playback_path") or entry["video_path"]
        if not Path(path).exists():
            raise HTTPException(404, _SRC_MISSING)
        # FileResponse serves HTTP range requests -> the browser <video> element streams it natively.
        # Cache-Control: this Starlette version's FileResponse sets ETag/Last-Modified but does NOT
        # honor conditional requests (verified: a matching If-None-Match still gets a full 200, not
        # 304) — so without an explicit max-age, every page refresh re-fetches the whole file (often
        # 40-50MB) with zero caching benefit, which is the actual cause of "videos take a long time to
        # load on refresh". The video file for a given vid is effectively immutable once imported, so a
        # day-long cache is safe; the rare case of replacing a clip's media (e.g. a VAST recovery) needs
        # a hard-refresh (⌘⇧R) or cache-clear to pick up, same as any long-lived static asset.
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, max-age=86400"})

    # ---- behaviors ----
    @app.get("/api/projects/{pid}/behaviors")
    def list_behaviors(pid: str):
        return _proj(pid).behaviors

    # ---- objects: what an object-directed bout can be on (objects.py). The project's own list, like
    # its behaviors: the HCM-outlined arena objects (feeder, cage wall, spout) plus any added by name
    # (an enrichment item, a nest), which can be picked but, having no outline, not suggested.
    @app.get("/api/projects/{pid}/objects")
    def list_objects(pid: str):
        return objects.project_objects(_proj(pid))

    @app.post("/api/projects/{pid}/objects")
    def add_object(pid: str, body: dict = Body(...)):
        try:
            obj = objects.add_object(_proj(pid), body.get("name"))
        except ValueError as e:
            raise HTTPException(409, str(e))
        elog.log(pid, "object_add", object_id=obj["id"], name=obj["name"])
        return obj

    @app.delete("/api/projects/{pid}/objects/{oid}")
    def delete_object(pid: str, oid: str):
        """Remove an object from the project's list, the HCM arena defaults included (another
        experiment has no feeder). Bouts already labeled with it keep its id, which the GUI then shows
        as is, and the clips' outlines are not touched. Adding a default back by name restores it."""
        p = _proj(pid)
        objs = objects.project_objects(p)
        o = next((x for x in objs if x["id"] == oid), None)
        if o is None:
            raise HTTPException(404, "object not found")
        p.manifest["objects"] = [x for x in objs if x["id"] != oid]
        p.save()
        elog.log(pid, "object_delete", object_id=oid)
        return {"deleted": oid}

    @app.get("/api/projects/{pid}/videos/{vid}/object-suggest")
    def object_suggest(pid: str, vid: str, track: int, start: int, end: int):
        """Rank the project's objects for one bout by how near the acting animal's nose stays to each
        outlined one (objects.suggest). Read-only."""
        p = _video(pid, vid)
        entry = p.video(vid) or {}
        poses, nose = None, None
        if entry.get("has_poses"):
            try:
                ov = vm._get(pid, vid)
                poses = ov.poses()
                nose = resolve_roles(ov.node_names, p.manifest.get("skeleton_roles")).get("nose")
            except Exception:  # noqa: BLE001  -- no suggestion is fine; never fail the picker over it
                poses, nose = None, None
        return objects.suggest(p, entry, poses, nose, track, start, end)

    @app.post("/api/projects/{pid}/behaviors")
    def add_behavior(pid: str, body: NewBehavior):
        from .featurestore import suggest_feature_set
        try:
            beh = _proj(pid).add_behavior(body.name, body.color, body.key)
        except ValueError as e:
            raise HTTPException(409, str(e))
        # never start a behavior on 'all' by accident: use the caller's choice, else auto-suggest from the name.
        fset, reason = (body.feature_set, "explicit choice") if body.feature_set else suggest_feature_set(body.name)
        if fset:
            beh = _proj(pid).update_behavior(beh["id"], feature_set=fset)
        beh["suggested_feature_set"] = fset
        beh["suggest_reason"] = reason
        return beh

    @app.get("/api/projects/{pid}/suggest-feature-set")
    def suggest_fset(pid: str, name: str):
        """Preview the auto-suggested feature set for a behavior name (so the create dialog can pre-select
        it and show why), grounded in the empirical axis rule."""
        from .featurestore import suggest_feature_set
        fset, reason = suggest_feature_set(name)
        return {"feature_set": fset, "reason": reason}

    @app.put("/api/projects/{pid}/behaviors/{bid}")
    def edit_behavior(pid: str, bid: int, body: EditBehavior):
        try:
            return _proj(pid).update_behavior(bid, **body.model_dump())
        except KeyError:
            raise HTTPException(404, "behavior not found")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.put("/api/projects/{pid}/behaviors/{bid}/postproc")
    def set_postproc(pid: str, bid: int, body: dict = Body(...)):
        """Per-behavior detection postprocessing: the detection threshold (`hi`, with `lo` trailing
        it) and the minimum bout length (`min_bout`, and `min_cand` for the review floor). Persisted
        on the behavior so ONE control governs both the timeline's predicted-bout lane AND the review
        candidate queue (predictor.candidates reads beh['postproc']), and it survives a reload. Only
        the keys sent are changed; unknown keys are ignored."""
        proj = _behavior(pid, bid)
        beh = next(b for b in proj.behaviors if b["id"] == bid)
        pp = dict(beh.get("postproc") or {})
        for k in ("hi", "lo"):
            if k in body:
                v = float(body[k])
                if not 0.0 < v < 1.0:
                    raise HTTPException(400, f"{k} must be between 0 and 1")
                pp[k] = v
        for k in ("min_bout", "min_cand"):
            if k in body:
                v = int(body[k])
                if v < 1:
                    raise HTTPException(400, f"{k} must be at least 1 frame")
                pp[k] = v
        beh["postproc"] = pp
        proj.save()
        return pp

    @app.post("/api/projects/{pid}/behaviors/{bid}/clone")
    def clone_behavior(pid: str, bid: int, with_labels: bool = False):
        """Create a parallel behavior for A/B comparison. with_labels=False -> empty (relabel from
        scratch, e.g. to compare how many labels are needed). with_labels=True -> copy the source's
        INITIAL/seed labels only (hand-painted 'manual' + 'imported', NOT the candidate-review labels)
        so the clone shares the same starting point but runs its OWN candidate process + further
        labeling independently on the new model."""
        _behavior(pid, bid)
        try:
            nb = _proj(pid).clone_behavior(bid)
        except KeyError:
            raise HTTPException(404, "behavior not found")
        if with_labels:
            nb["labels_copied"] = labels.copy_labels(pid, bid, nb["id"], initial_only=True)["frames_copied"]
        return nb

    @app.post("/api/projects/{pid}/behaviors/{bid}/copy-labels-from/{src_bid}")
    def copy_labels(pid: str, bid: int, src_bid: int, initial_only: bool = True):
        """Overwrite this behavior's labels with a copy of another behavior's. initial_only=True (default)
        copies only the seed labels (excludes candidate-review labels); pass initial_only=false for a
        fully-identical copy."""
        _behavior(pid, bid); _behavior(pid, src_bid)
        return labels.copy_labels(pid, src_bid, bid, initial_only=initial_only)

    @app.delete("/api/projects/{pid}/behaviors/{bid}")
    def delete_behavior(pid: str, bid: int):
        _proj(pid).delete_behavior(bid)
        labels.delete_behavior(pid, bid)  # cascade
        return {"ok": True}

    # ---- labels (half-open [start, end); PUT overwrites, DELETE -> unlabeled) ----
    @app.get("/api/projects/{pid}/labels/{vid}")
    def get_labels(pid: str, vid: str, track: int = 0, behavior: int | None = None):
        _video(pid, vid)
        return labels.get_runs_src(pid, vid, track, behavior)   # [start, end, value, source] per run

    @app.put("/api/projects/{pid}/labels/{vid}")
    def put_labels(pid: str, vid: str, spans: list[LabelSpan]):
        p = _video(pid, vid)
        rows = [s.model_dump() for s in spans]
        # an object must be on the project's list; ids already stored on this clip stay writable, so a
        # removed object's old bouts can still be re-saved around an edit
        known = objects.object_ids(p) | {str(o) for o in labels.stored_objects(pid, vid)}
        bad = sorted({i for r in rows for i in obj_ids(r["object"]) if i not in known})
        if bad:
            raise HTTPException(400, f"unknown object(s) {bad}; add them to the project first")
        # Hard backstop for the social window: even if a client bypasses the GUI's paint clamp (a
        # direct API call, an importer, a stale tab), a label can never land outside the window a
        # clip has set -- clip each span to the intersection, drop it if there is none. A clip with
        # no window (e.g. an alone-condition control) is unaffected.
        entry = p.video(vid) or {}
        ws, we = entry.get("social_start"), entry.get("social_end")
        if ws is not None and we is not None:
            clipped = []
            for r in rows:
                s, e = max(r["start"], ws), min(r["end"], we)
                if e > s:
                    clipped.append({**r, "start": s, "end": e})
            rows = clipped
        labels.put_spans(pid, vid, rows)
        # Server-side backstop for the event log: the browser's semantic events (which paint, which
        # accept) are richer, but they live in a queue that a closed tab or a crash can lose. Every
        # label that reaches disk is on record here regardless.
        elog.log(pid, "label_write", video_id=vid, n_spans=len(rows),
                 frames=sum(max(0, r["end"] - r["start"]) for r in rows),
                 behaviors=sorted({r["behavior_id"] for r in rows}),
                 tracks=sorted({r["track"] for r in rows}),
                 targets=sorted({r.get("target", -1) for r in rows}),
                 sources=sorted({r.get("source") or "manual" for r in rows}))
        return {"ok": True}

    @app.delete("/api/projects/{pid}/labels/{vid}")
    def delete_labels(pid: str, vid: str, behavior: int, track: int, start: int, end: int):
        _video(pid, vid)
        labels.delete_range(pid, vid, behavior, track, start, end)
        elog.log(pid, "label_clear", video_id=vid, behavior_id=behavior, track=track,
                 start=start, end=end, frames=max(0, end - start))
        return {"ok": True}

    @app.get("/api/projects/{pid}/label-stats")
    def label_stats(pid: str):
        """Provenance of the current labels — per behavior/track/source bout+frame counts."""
        _proj(pid)
        return labels.source_stats(pid)

    @app.get("/api/projects/{pid}/labels.csv")
    def labels_csv(pid: str, value: str = "pos"):
        """Export the whole project's labels as one CSV — a row per bout across every clip, track and
        behavior, with behavior/clip names, frame span and (when fps is known) seconds. `value=pos`
        (default) keeps Happening bouts; `value=all` includes Not-happening/Unknown. Reads the current
        parquets, so the `.parquet.bak` backups are never exported."""
        import csv as _csv
        import io as _io
        proj = _proj(pid)
        rows = labels.export_bouts(pid, positives_only=(value != "all"))
        buf = _io.StringIO()
        w = _csv.DictWriter(buf, fieldnames=LabelStore.EXPORT_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        fname = f"{proj.name or pid}-labels.csv".replace("/", "_").replace(" ", "_")
        return Response(content=buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"',
                                 "Cache-Control": "no-cache"})

    # ---- annotation event log + timing rollup (events.py) ----
    # How long does a round of annotation actually take, and is the human-in-the-loop loop cheaper
    # than painting labels by hand? Nothing else on disk can answer that: labels record WHAT was
    # annotated, history.json records accuracy per bout — neither records the clock.
    @app.post("/api/projects/{pid}/events")
    def post_events(pid: str, body: EventBatch):
        """Flush of the browser's event queue. Fire-and-forget from the client's point of view."""
        _proj(pid)
        try:
            return elog.append(pid, body.session, body.events)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/projects/{pid}/events/sessions")
    def list_event_sessions(pid: str):
        _proj(pid)
        return {"sessions": elog.sessions(pid)}

    @app.get("/api/projects/{pid}/events.jsonl")
    def download_events(pid: str, session: str | None = None):
        """The raw log, newline-delimited JSON — for pandas/duckdb, or for archiving with the project."""
        _proj(pid)
        recs = elog.read(pid, [session] if session else None)
        body = "\n".join(json.dumps(r, separators=(",", ":"), default=str) for r in recs) + "\n"
        return Response(content=body, media_type="application/x-ndjson",
                        headers={"Content-Disposition": f'attachment; filename="{pid}-events.jsonl"',
                                 "Cache-Control": "no-cache"})

    @app.get("/api/projects/{pid}/timing")
    def timing(pid: str, behavior: int | None = None, session: str | None = None,
               gap_cap_s: float = 15.0, idle_break_s: float = 120.0):
        """Per-round human time (labeling vs reviewing), compute time, what was produced, and the
        model that came out — plus the manual-vs-review headline. `gap_cap_s`/`idle_break_s` tune
        what counts as working time; the defaults are deliberately conservative (see events.py)."""
        _proj(pid)
        return elog.summarize(pid, [session] if session else None, gap_cap_s=gap_cap_s,
                              idle_break_s=idle_break_s, behavior_id=behavior)

    @app.get("/api/projects/{pid}/timing.csv")
    def timing_csv(pid: str, behavior: int | None = None, session: str | None = None,
                   gap_cap_s: float = 15.0, idle_break_s: float = 120.0):
        _proj(pid)
        summary = elog.summarize(pid, [session] if session else None, gap_cap_s=gap_cap_s,
                                 idle_break_s=idle_break_s, behavior_id=behavior)
        return Response(content=rounds_csv(summary), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{pid}-rounds.csv"',
                                 "Cache-Control": "no-cache"})

    web = Path(__file__).parent / "web"
    # --- HiDRA support endpoints ---------------------------------------------------------------
    @app.get("/api/hidra/status")
    def hidra_status():
        """Feature detection for the GUI. Present always; `can_infer` says whether Predict will work.

        `heads` is 0 until a checkout is found, which is what used to make the GUI hide the whole
        feature with no explanation. It now shows the setup row instead, driven by `why` and by
        `home_source`/`python_source` (gui / env / default), so a new user can see that HiDRA exists,
        what is missing, and where the current paths came from."""
        rt = hidra.runtime()
        return {**rt, "heads": len(hidra.catalog())}

    @app.put("/api/hidra/config")
    def set_hidra_config(body: dict = Body(...)):
        """Point the integration at a checkout, from the GUI, and re-probe.

        Persisted to <projects_root>/settings.json so it survives a restart. Returns the same shape
        as /status, already re-probed, so the GUI can show the outcome of the change immediately
        rather than asking the user to reload and guess.

        Note what this does NOT do: it never installs anything and never runs the checkout. The
        probe executes the interpreter once as `<python> -c "import jax"` -- the same thing
        HIDRA_PYTHON already caused before this endpoint existed. The server binds 127.0.0.1 for a
        single local user, the same trust level under which it already accepts server-side video
        paths."""
        home, py = body.get("home"), body.get("python")
        for label, val in (("home", home), ("python", py)):
            if val is not None and not isinstance(val, str):
                raise HTTPException(400, f"{label} must be a string path")
        config.save_app_settings(settings.projects_root,
                                 {"hidra_home": (home or "").strip(),
                                  "hidra_python": (py or "").strip()})
        hidra.configure(home, py)
        rt = hidra.runtime()
        return {**rt, "heads": len(hidra.catalog())}

    @app.get("/api/hidra/heads")
    def hidra_heads():
        """The shipped (lab, action) heads, for the behavior->classifier picker."""
        return hidra.catalog()

    @app.put("/api/projects/{pid}/behaviors/{bid}/hidra")
    def set_hidra_head(pid: str, bid: int, body: dict = Body(...)):
        """Bind a behavior to a head — or unbind it by posting an empty action.

        Bound is what makes Predict and Train use HiDRA for this behavior; unbound falls back to
        this project's own model, so the two can coexist in one project."""
        _behavior(pid, bid)
        proj = store.get(pid)
        beh = next(b for b in proj.behaviors if b["id"] == bid)
        action = (body.get("action") or "").strip()
        if not action:
            beh.pop("hidra", None)
        else:
            known = {(h["lab"], h["action"]) for h in hidra.catalog()}
            lab = (body.get("lab") or "").strip()
            if known and (lab, action) not in known:
                raise HTTPException(400, f"no such head: ({lab}, {action})")
            # Fall back to the action's own default, not a blanket "scene". The catalogue already
            # serves that default (hidra.catalog() fills each head's `collapse` from it) and the
            # GUI sends it back explicitly, so the two agreed only because the GUI did the work.
            # Any other caller -- a script, a notebook, the API -- got "scene" for a self-directed
            # action, which is a different question with a different answer: scene and directed
            # differ by more than 0.2 AUROC on the same head and the same labels.
            collapse = (body.get("collapse") or hidra.default_collapse(action)).strip()
            if collapse not in {c.value for c in hidra.Collapse}:
                raise HTTPException(400, "collapse must be self, scene or directed")
            rate = float(body.get("rate", 0.15))
            if not 0 < rate < 1:
                raise HTTPException(400, "rate must be between 0 and 1")
            beh["hidra"] = hidra.rebind(beh.get("hidra"), lab, action, collapse, rate)
        proj.save()
        return beh.get("hidra", {})

    @app.put("/api/projects/{pid}/behaviors/{bid}/hidra/options")
    def set_hidra_options(pid: str, bid: int, body: dict = Body(...)):
        """Training switches for a bound head. `train_on`: all, window or reviewed (see
        _hidra_train). `reviewed_only` is the older switch: fine-tune on the frames you reviewed
        and nothing else, instead of counting every unreviewed frame as a negative. Takes effect at
        the next fine-tune. The current checkpoint is unchanged."""
        _behavior(pid, bid)
        proj = store.get(pid)
        beh = next(b for b in proj.behaviors if b["id"] == bid)
        if not beh.get("hidra", {}).get("action"):
            raise HTTPException(409, "bind this behavior to a HiDRA classifier first")
        if "reviewed_only" in body:
            beh["hidra"]["reviewed_only"] = bool(body["reviewed_only"])
            beh["hidra"]["train_on"] = "reviewed" if body["reviewed_only"] else "all"
        if "train_on" in body:
            if body["train_on"] not in hidra.TRAIN_ON:
                raise HTTPException(400, f"train_on must be one of {sorted(hidra.TRAIN_ON)}")
            beh["hidra"]["train_on"] = body["train_on"]
            beh["hidra"]["reviewed_only"] = body["train_on"] == "reviewed"
        proj.save()
        return beh["hidra"]

    # ---- model comparison (shown in 🧠 Models): zero-shot vs each fine-tune vs native, on a held-out test clip
    # ── 🧠 Models overview: every behavior's models and which clips show the one in use ──────────
    @app.get("/api/projects/{pid}/models")
    def models_overview(pid: str):
        """Per behavior: its models (in use, when trained, what each learned from) and, per clip,
        whether the predictions come from the model in use (current / older / none / blocked). Reads
        small files only, so it is quick on a ~200-clip project. Scores come from /compare."""
        from . import modelsview
        proj = _proj(pid)

        def hidra_block(entry: dict) -> str | None:
            return None if _effective_ppc(proj, entry)[0] else "no px/cm (HiDRA needs the clip's scale)"
        out = modelsview.overview(store, predictor, trainer, pid, hidra_block)
        for b in out["behaviors"]:                  # a sweep still running (e.g. started before a page reload)
            j = _running_sweep(pid, b["behavior_id"])
            if j is not None:
                snap = j.snapshot()
                b["sweep"] = {"job_id": j.id, "pct": snap.get("pct"), "msg": snap.get("msg")}
        return out

    _sweeps: dict[tuple[str, int], str] = {}          # (pid, bid) -> job id of a running "predict these clips"

    def _running_sweep(pid: str, bid: int):
        jid = _sweeps.get((pid, bid))
        j = jobs.get(jid) if jid else None
        return j if j is not None and j.status not in ("done", "error", "cancelled") else None

    @app.post("/api/projects/{pid}/behaviors/{bid}/predict")
    def predict_behavior_clips(pid: str, bid: int, videos: str | None = None):
        """Predict ONE behavior with the model in use, on the clips listed in `videos` (comma-separated,
        in that order), or on every clip whose predictions are out of date when omitted (held-out
        test clips first). Other behaviors' predictions are left alone. Each clip is its own step: a
        clip that fails is reported and the rest go on; ■ Stop (POST /jobs/{jid}/cancel) keeps what
        is already done. HiDRA takes its one-at-a-time lock per clip, so a ▶ Predict or a fine-tune
        clicked meanwhile gets in between clips instead of waiting hours."""
        from . import modelsview
        proj = _behavior(pid, bid)
        beh = next(b for b in proj.behaviors if b["id"] == bid)
        if _running_sweep(pid, bid) is not None:
            raise HTTPException(409, f"already predicting {beh.get('name')} — its progress and ■ Stop are on its card in 🧠 Models")
        hidra_bound = bool((beh.get("hidra") or {}).get("action"))
        if hidra_bound:
            from .predict import weights_mtime
            h = beh["hidra"]
            if h.get("weights") and weights_mtime(h["weights"]) is None:
                raise HTTPException(409, "the fine-tuned checkpoints in use are missing from disk, so predicting "
                                         "would only give the zero-shot head — fine-tune again first")
        elif not trainer.model_meta(pid, bid):
            raise HTTPException(409, "this behavior has no model yet — ⚙ Train it (or pick a HiDRA head) first")
        if videos is None:
            def hidra_block(entry: dict) -> str | None:
                return None if _effective_ppc(proj, entry)[0] else "no px/cm"
            ov = modelsview.overview(store, predictor, trainer, pid, hidra_block)
            targets = next(b for b in ov["behaviors"] if b["behavior_id"] == bid)["fixable"]
        else:
            known = {v["video_id"] for v in proj.videos}
            targets = [v for v in dict.fromkeys(x.strip() for x in videos.split(",")) if v and v in known]
        if not targets:
            raise HTTPException(409, "nothing to predict — every clip is up to date (or can't be predicted)")
        name = beh.get("name") or f"behavior {bid}"

        def job(progress):
            done, skipped, n = [], [], len(targets)
            model = meta = None
            if not hidra_bound:
                model, meta = trainer.load_model_and_meta(pid, bid)   # the version is captured WITH the model
                if model is None:
                    raise RuntimeError("this behavior's model is gone — train it again")
            for i, vid in enumerate(targets):
                lo, span = int(100 * i / n), max(1, int(100 / n))
                step = lambda p, m, lo=lo, span=span, i=i: progress(lo + int(p * span / 100), f"{name}: clip {i + 1}/{n} · {m}")
                try:
                    step(0, "starting")                      # a ■ Stop lands here, between clips
                    entry = store.get(pid).video(vid)
                    if entry is None:
                        raise RuntimeError("no longer in the project")
                    if not entry.get("has_poses"):
                        raise RuntimeError("no tracking file")
                    live = next((b for b in store.get(pid).behaviors if b["id"] == bid), None)
                    if live is None or bool((live.get("hidra") or {}).get("action")) != hidra_bound:
                        skipped.append({"video_id": vid, "reason": "the behavior was deleted, or bound/unbound to a "
                                                                   "HiDRA head, while predicting — the rest were left alone"})
                        break
                    if hidra_bound:
                        with _hidra_exclusive(step, f"predicting {name}"):
                            live = next((b for b in store.get(pid).behaviors if b["id"] == bid), None)
                            if live is None or not (live.get("hidra") or {}).get("action"):
                                skipped.append({"video_id": vid, "reason": "the behavior was unbound or deleted"})
                                break
                            _hidra_predict(pid, vid, [live], step)
                    else:
                        now = trainer.model_meta(pid, bid) or {}
                        if now.get("version") != (meta or {}).get("version"):   # a Train finished meanwhile: use the new model,
                            model, meta = trainer.load_model_and_meta(pid, bid)  # never write the old one over its lanes
                            if model is None:
                                skipped.append({"video_id": vid, "reason": "the behavior's model is gone"})
                                break
                        if features.status(pid, vid)["status"] != "ready":
                            features.compute(pid, vid, lambda p, m, step=step: step(int(p * 0.8), f"features: {m}"))
                        status = predictor.predict_one(pid, vid, bid, model=model, meta=meta)
                        if status != "ok":
                            raise RuntimeError(status)
                    done.append(vid)
                except JobCancelled:
                    return {"behavior_id": bid, "videos": done, "skipped": skipped, "total": n, "stopped": True}
                except Exception as e:  # noqa: BLE001 -- one clip's failure never ends the sweep
                    skipped.append({"video_id": vid, "reason": str(e)[:300]})
            out = {"behavior_id": bid, "videos": done, "skipped": skipped, "total": n}
            try:
                progress(100, f"{name}: done")
            except JobCancelled:                             # Stop after the last clip: nothing left to stop
                out["stopped"] = True
            return out

        # its own job kind: a long background sweep is not the "predict" a human sits and waits for, which
        # the annotation-time rounds count as compute time (events.py)
        # target_behavior_id, not behavior_id: the event log's rounds follow behavior_id, and a background
        # sweep of one behavior must not split the round of the behavior being labeled meanwhile
        j = _timed_job("predict_clips", pid, job, {"pid": pid, "target_behavior_id": bid, "n_clips": len(targets)},
                       lambda r: {"n_done": len(r.get("videos") or []), "n_skipped": len(r.get("skipped") or []),
                                  "stopped": bool(r.get("stopped"))})
        _sweeps[(pid, bid)] = j.id
        return {"job_id": j.id, "videos": targets}

    @app.get("/api/projects/{pid}/behaviors/{bid}/compare")
    def compare_models(pid: str, bid: int):
        from . import modelcompare
        _behavior(pid, bid)
        return modelcompare.compare(store, labels, pid, bid)

    @app.post("/api/projects/{pid}/behaviors/{bid}/compare/run")
    def compare_run(pid: str, bid: int, model: str):
        """Predict the test clip(s) with one specific model — "zs" (the zero-shot head) or
        "ft-<run_id>" (a kept fine-tune) — into the comparison store only. The timeline's lane, its
        provenance and the review queue are not touched."""
        _behavior(pid, bid)
        proj = store.get(pid)
        beh = next(b for b in proj.behaviors if b["id"] == bid)
        h = beh.get("hidra") or {}
        if not h.get("action"):
            raise HTTPException(409, "this behavior is not bound to a HiDRA head")
        tests = [v["video_id"] for v in proj.videos if v.get("role") == "test"]
        if not tests:
            raise HTTPException(409, "mark a clip as the test clip first")
        if model == "zs":
            spec = {"weights": None, "run_id": None}
        else:
            from .predict import ft_model_key, weights_mtime
            run = next((r for r in beh.get("hidra_runs", []) if ft_model_key(r["run_id"]) == model), None)
            if run is None:
                raise HTTPException(404, f"no fine-tune {model}")
            if (run.get("lab"), run.get("action")) != (h.get("lab"), h.get("action")):
                raise HTTPException(409, "that fine-tune belongs to a different head than the one bound now")
            if not run.get("models_kept") or weights_mtime(run.get("weights")) is None:
                raise HTTPException(409, "that fine-tune's checkpoints were pruned (only the last "
                                         f"{FINETUNES_KEPT} are kept), so it can't be re-run")
            spec = {"weights": run["weights"], "run_id": run["run_id"]}

        def job(progress):
            done = []
            with _hidra_exclusive(progress, "scoring the test clip"):     # one HiDRA job at a time, like Predict
                for i, vid in enumerate(tests):
                    lo, span = int(100 * i / len(tests)), max(1, int(100 / len(tests)))
                    _hidra_predict(pid, vid, [beh], lambda p, m, lo=lo, span=span: progress(lo + int(p * span / 100), m), model=spec)
                    done.append(vid)
            return {"model": model, "videos": done}
        j = _timed_job("compare", pid, job, {"pid": pid, "behavior_id": bid, "model": model})   # logged like Predict: compute time
        return {"job_id": j.id}

    @app.put("/api/projects/{pid}/videos/{vid}/role")
    def set_video_role(pid: str, vid: str, body: dict = Body(...)):
        """role "test" holds a clip out of ALL training (HiDRA fine-tunes and the project model) so
        the model comparison has a fair score; null puts it back."""
        proj = _video(pid, vid)
        role = body.get("role")
        if role not in (None, "test"):
            raise HTTPException(400, 'role must be "test" or null')
        entry = proj.video(vid)
        if role:
            entry["role"] = role
        else:
            entry.pop("role", None)
        proj.save()
        elog.log(pid, "video_role", video_id=vid, role=role)
        return {"video_id": vid, "role": role}

    app.mount("/", StaticFiles(directory=str(web), html=True), name="web")
    return app
