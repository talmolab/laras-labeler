"""Feature builds on several threads at once, and .slp files whose track list doesn't match their
pose columns."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import sleap_io as sio

from laras_labeler import features
from laras_labeler.video import OpenVideo

# Several threads build features at once, as the server's jobs and requests do. bottleneck is
# switched off so xarray reaches for numbagg, as it does on some Mac installs, and numba is held to
# its workqueue layer, the only one a pip install has on a Mac. Before the fix this aborted the
# process: "Numba workqueue threading layer is terminating: Concurrent access has been detected."
_THREADS = textwrap.dedent("""
    import threading
    import numpy as np
    import xarray as xr
    xr.set_options(use_bottleneck=False)
    from laras_labeler import features

    rng = np.random.default_rng(0)
    F, T, N = 20000, 3, 9
    pose = rng.normal(300, 50, (F, T, N, 3)).astype("float32")
    pose[..., 2] = rng.uniform(0, 1, (F, T, N))
    pose[rng.uniform(size=(F, T, N)) < 0.1] = np.nan
    nodes = [f"n{i}" for i in range(N)]
    tracks = [f"track_{i}" for i in range(T)]

    def build():
        for _ in range(3):
            features.compute_per_track_features(pose, nodes, tracks, 30.0, {"confidence_threshold": 0.3}, None)

    threads = [threading.Thread(target=build, name=f"job-{i}") for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("ok")
""")


def test_parallel_feature_builds_do_not_abort():
    env = dict(os.environ, NUMBA_THREADING_LAYER="workqueue")
    r = subprocess.run([sys.executable, "-c", _THREADS], env=env, capture_output=True, text=True,
                       timeout=600, check=False)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    assert r.stdout.strip().endswith("ok")


def _untracked_slp(path, n_frames=60, n_tracks=3):
    """A one-animal file whose tracker started a new track twice: three tracks, one instance a frame."""
    skel = sio.Skeleton(["nose", "neck", "tail_base"])
    tracks = [sio.Track(f"track_{i}") for i in range(n_tracks)]
    video = sio.Video(filename=str(path.with_suffix(".mp4")))
    rng = np.random.default_rng(1)
    frames = []
    for f in range(n_frames):
        pts = rng.normal(200, 20, (3, 2))
        inst = sio.PredictedInstance.from_numpy(pts, skeleton=skel, point_scores=np.full(3, 0.9),
                                                score=0.9, track=tracks[f * n_tracks // n_frames])
        frames.append(sio.LabeledFrame(video=video, frame_idx=f, instances=[inst]))
    sio.Labels(labeled_frames=frames, videos=[video], skeletons=[skel], tracks=tracks).save(str(path))
    return path


def test_track_names_follow_the_pose_columns(tmp_path):
    slp = _untracked_slp(tmp_path / "one_mouse.slp")
    ov = OpenVideo(str(slp.with_suffix(".mp4")), str(slp))
    poses = ov.poses()
    assert poses.shape[1] == 1                              # sleap-io's untracked mode: one column
    assert ov.track_names == ["track_0"]
    assert ov.skeleton()["tracks"] == ["track_0"]
    X = features.compute_per_track_features(poses, ov.node_names, ov.track_names, 30.0, {}, None)[0]
    assert X.shape[:2] == (poses.shape[0], 1)
