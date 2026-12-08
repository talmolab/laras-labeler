"""scripts/find_id_swaps.py: two tracks trading mice is found at the right frame; crossing, huddling and
ordinary running are not mistaken for swaps."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("find_id_swaps", Path(__file__).resolve().parents[1] / "scripts" / "find_id_swaps.py")
fis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fis)

NAMES = ["Nose", "EarL", "Spine", "TTI", "Tail_0", "TailTip"]
FPS = 50.0


def poses(paths):
    """paths (F, M, 2) body positions -> (F, M, N, 3) poses: nose 40 px ahead, tail behind (it flails)."""
    rng = np.random.default_rng(0)
    F, M = paths.shape[:2]
    P = np.zeros((F, M, len(NAMES), 3))
    off = np.array([[25, 0], [15, 8], [0, 0], [-15, 0], [-30, 0], [-60, 0]], float)
    for k, o in enumerate(off):
        P[:, :, k, :2] = paths + o + (rng.normal(0, 15, (F, M, 2)) if k >= 4 else rng.normal(0, 1, (F, M, 2)))
    P[..., 2] = 0.9
    return P


def walk(rng, start, F, step=2.0):
    return start + np.cumsum(rng.normal(0, step, (F, 2)), axis=0)


def events(paths, tracks_of=None):
    P = poses(paths)
    if tracks_of is not None:                                       # which mouse each track follows, per frame
        P = np.take_along_axis(P, tracks_of[:, :, None, None], axis=1)
    C = fis.centroids(P, NAMES)
    return fis.find_swaps(C, FPS, fis.body_length(P, NAMES))


def test_a_swap_between_two_tracks_is_found_where_it_happens():
    rng = np.random.default_rng(1)
    F = 1500
    paths = np.stack([walk(rng, [100, 100], F), walk(rng, [400, 300], F)], 1)
    who = np.tile([0, 1], (F, 1))
    who[700:] = [1, 0]
    ev = events(paths, who)
    sw = [e for e in ev if e["kind"] == "swap"]
    assert len(sw) == 1 and sw[0]["frame"] == 700 and sw[0]["tracks"] == (0, 1), ev


def test_crossing_huddling_and_running_are_not_swaps():
    rng = np.random.default_rng(2)
    F = 1500
    x = np.linspace(50, 450, F)
    crossing = np.stack([np.stack([x, np.full(F, 200.0)], 1), np.stack([x[::-1], np.full(F, 210.0)], 1)], 1)
    huddle = np.stack([200 + rng.normal(0, 3, (F, 2)), 215 + rng.normal(0, 3, (F, 2))], 1)
    running = np.stack([walk(rng, [100, 100], F, step=6.0), walk(rng, [500, 400], F, step=6.0)], 1)
    for paths in (crossing, huddle, running):
        assert [e for e in events(paths) if e["kind"] == "swap"] == []


def test_three_mice_names_the_pair_that_swapped():
    rng = np.random.default_rng(3)
    F = 1200
    paths = np.stack([walk(rng, [100, 100], F), walk(rng, [400, 100], F), walk(rng, [250, 400], F)], 1)
    who = np.tile([0, 1, 2], (F, 1))
    who[400:] = [2, 1, 0]
    sw = [e for e in events(paths, who) if e["kind"] == "swap"]
    assert [(e["frame"], e["tracks"]) for e in sw] == [(400, (0, 2))]


def test_reads_a_project_and_writes_the_csv(tmp_path):
    import json
    import sleap_io as sio
    rng = np.random.default_rng(4)
    F = 600
    paths = np.stack([walk(rng, [100, 100], F), walk(rng, [400, 300], F)], 1)
    P = poses(paths)
    P[300:] = P[300:, ::-1]                                         # tracks trade mice at frame 300
    sk = sio.Skeleton(NAMES)
    tracks = [sio.Track("mouse_0"), sio.Track("mouse_1")]
    vid = sio.Video(filename=str(tmp_path / "clip.mp4"), open_backend=False)
    lfs = [sio.LabeledFrame(video=vid, frame_idx=f, instances=[
        sio.PredictedInstance.from_numpy(P[f, t, :, :2], skeleton=sk, track=tracks[t], point_scores=P[f, t, :, 2], score=1.0)
        for t in range(2)]) for f in range(F)]
    slp = tmp_path / "clip.reid.slp"
    sio.save_slp(sio.Labels(labeled_frames=lfs, videos=[vid], skeletons=[sk], tracks=tracks), str(slp))
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "project.json").write_text(json.dumps({"videos": [{"video_id": "clip", "slp_path": str(slp), "fps": 50.0, "n_frames": F}]}))
    assert fis.main([str(proj)]) == 0
    rows = (proj / "id_swaps.csv").read_text().splitlines()
    assert len(rows) == 2 and rows[1].startswith("clip,300,0:06.0,swap,mouse_0 <-> mouse_1"), rows
