"""Arena-object outlines: set per clip (and per camera view), the nearest-object features they feed,
the object feature sets, and the object suggestion.

    python -m pytest tests/test_object_rois.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from laras_labeler import features, objects
from laras_labeler.app import create_app
from laras_labeler.config import Settings
from laras_labeler.featurestore import select_feature_cols, suggest_feature_set
from laras_labeler.project import DEFAULT_FEATURE_CONFIG, ProjectStore

N, FPS = 24, 40.0
NODES = ["nose", "neck", "tail_base"]
TUNNEL = [[100, 100], [200, 100], [200, 200], [100, 200]]
LADDER = [[400, 100], [480, 100], [480, 180], [400, 180]]


def _video(path: Path, n: int, w: int, h: int) -> None:
    import cv2
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h), isColor=False)
    for f in range(n):
        vw.write(np.full((h, w), (7 * f) % 256, "uint8"))
    vw.release()


def _slp(path: Path, video_path: Path, n: int) -> None:
    import sleap_io as sio
    skel = sio.Skeleton(nodes=list(NODES), edges=[("nose", "neck"), ("neck", "tail_base")])
    video = sio.Video.from_filename(str(video_path))
    track = sio.Track(name="mouse1")
    frames = [sio.LabeledFrame(video=video, frame_idx=f, instances=[sio.PredictedInstance.from_numpy(
        points_data=np.array([[150, 150, 1], [150, 170, 1], [150, 190, 1]], "float32"), skeleton=skel,
        track=track, score=1.0)]) for f in range(n)]
    sio.save_file(sio.Labels(labeled_frames=frames, videos=[video], skeletons=[skel], tracks=[track]), str(path))


@pytest.fixture()
def clip():
    root = Path(tempfile.mkdtemp())
    media = root / "media"
    media.mkdir()
    for name, (w, h) in {"a": (640, 480), "b": (640, 480)}.items():
        _video(media / f"{name}.mp4", N, w, h)
        _slp(media / f"{name}.slp", media / f"{name}.mp4", N)
    store = ProjectStore(root / "projects")
    c = TestClient(create_app(Settings(projects_root=root / "projects"), store))
    pid = c.post("/api/projects", json={"name": "objects"}).json()["pid"]
    vid = c.post(f"/api/projects/{pid}/videos",
                 json={"video_path": str(media / "a.mp4"), "slp_path": str(media / "a.slp")}).json()["video_id"]
    c.post(f"/api/projects/{pid}/videos/{vid}/views",
           json={"name": "camB", "video_path": str(media / "b.mp4"), "slp_path": str(media / "b.slp")})
    return c, store, pid, vid


def test_set_outlines_on_the_clip_and_a_view(clip):
    c, store, pid, vid = clip
    url = f"/api/projects/{pid}/videos/{vid}/object-rois"
    meta = c.put(url, json={"rois": {"tunnel": TUNNEL, "triangle ladder": LADDER}}).json()
    assert {r["name"] for r in meta["object_rois"]} == {"tunnel", "triangle ladder"}
    ids = {r["name"]: r["id"] for r in meta["object_rois"]}
    assert ids == {"tunnel": "tunnel", "triangle ladder": "triangle_ladder"}
    # new names joined the project's object list, so bouts can be tagged with them
    listed = {o["id"] for o in c.get(f"/api/projects/{pid}/objects").json()}
    assert {"tunnel", "triangle_ladder"} <= listed

    meta = c.put(url, json={"rois": {"tunnel": [[1, 1], [9, 1], [9, 9]]}, "view": "camB"}).json()
    assert meta["views"][0]["object_rois"] == [{"name": "tunnel", "points": [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0]]}]
    assert len(meta["object_rois"]) == 2                 # the view's outlines are its own

    assert c.put(url, json={"rois": {"tunnel": [[1, 1], [2, 2]]}}).status_code == 400
    assert c.put(url, json={"rois": {"tunnel": TUNNEL}, "view": "nope"}).status_code == 404
    assert c.put(url, json={"rois": {}}).json()["object_rois"] == []


def test_suggest_uses_the_clip_outlines(clip):
    c, store, pid, vid = clip
    c.put(f"/api/projects/{pid}/videos/{vid}/object-rois", json={"rois": {"tunnel": TUNNEL, "triangle ladder": LADDER}})
    proj = store.get(pid)
    entry = proj.video(vid)
    geo = objects.geometry(proj, entry)
    assert geo["tunnel"][0] == "polygon" and geo["triangle_ladder"][0] == "polygon"
    poses = np.zeros((N, 1, 3, 3), "float32")
    poses[..., 0], poses[..., 1], poses[..., 2] = 150, 150, 1          # nose inside the tunnel
    got = objects.suggest(proj, entry, poses, 0, 0, 0, N)
    assert got["suggested"] == "tunnel"


def _pose(path_xy):
    """(F, 1, 3, 3): nose at path_xy, the body trailing 30 px behind along -x."""
    F = len(path_xy)
    p = np.zeros((F, 1, 3, 3), "float64")
    for k, off in enumerate((0, 15, 30)):
        p[:, 0, k, 0] = path_xy[:, 0] - off
        p[:, 0, k, 1] = path_xy[:, 1]
    p[..., 2] = 1.0
    return p


def test_nearest_object_features():
    F = 400
    x = np.linspace(20, 300, F)                       # walks right along y=150: into the tunnel and out
    pose = _pose(np.c_[x, np.full(F, 150.0)])
    cfg = dict(DEFAULT_FEATURE_CONFIG, object_rois={"tunnel": TUNNEL, "triangle_ladder": LADDER})
    base, present, dropped, roles, *_ = features._base_features(pose, list(NODES), ["mouse1"], FPS, cfg, None)
    assert set(features.OBJECT_ROI) <= set(base)
    inside = (x > 105) & (x < 195)                    # clear of the edges, allowing for smoothing
    far = x < 60
    assert np.nanmin(base["obj_inside"][inside, 0]) == 1.0 and np.nanmax(base["obj_dist"][inside, 0]) == 0.0
    assert np.nanmax(base["obj_inside"][far, 0]) == 0.0 and np.nanmin(base["obj_dist"][far, 0]) > 0
    # walking toward the tunnel (heading +x, tunnel ahead): facing it and closing in
    assert np.nanmedian(base["obj_facing"][(x > 40) & (x < 80), 0]) < 0.3
    assert np.nanmedian(base["obj_approach"][(x > 40) & (x < 80), 0]) > 0

    no_obj, *_ = features._base_features(pose, list(NODES), ["mouse1"], FPS, dict(DEFAULT_FEATURE_CONFIG), None)
    assert not any(k.startswith("obj_") for k in no_obj)


def test_object_feature_sets():
    names = ["centroid_speed__mean", "obj_dist__mean", "cage_dist__mean", "spout_dist__mean", "social_nose_nose__mean"]
    pick = lambda s: [names[i] for i in select_feature_cols(names, s)]
    assert pick("objects") == ["obj_dist__mean"]
    assert pick("objects_pose") == ["centroid_speed__mean", "obj_dist__mean", "cage_dist__mean"]
    assert "obj_dist__mean" not in pick("pose") and "obj_dist__mean" not in pick("social_pose")
    assert suggest_feature_set("explores tunnel")[0] == "objects_pose"
    assert suggest_feature_set("object investigation")[0] == "objects_pose"
    assert suggest_feature_set("rearing")[0] == "no_social"       # unchanged


def test_outlines_change_the_clip_feature_hash(clip):
    c, store, pid, vid = clip
    from laras_labeler.featurestore import FeatureStore
    fs = FeatureStore(store, None)
    before = fs._expected_hashes(pid, vid)[0]
    c.put(f"/api/projects/{pid}/videos/{vid}/object-rois", json={"rois": {"tunnel": TUNNEL}})
    store._cache.clear() if hasattr(store, "_cache") else None
    after = fs._expected_hashes(pid, vid)[0]
    assert before != after
