#!/usr/bin/env python3
"""Find identity swaps in tracked .slp clips: moments when two tracks trade mice between frames.

A track should stay on one mouse for the whole clip. When track 1 suddenly sits where mouse 2 was while track 2
sits where mouse 1 was, the identities swapped, whether in the tracker or in a re-ID that renamed them. This
lists every such moment in each clip with its time, so the clips can be checked in the labeler and the swaps
reported to whoever made the identities.

    # every clip of a labeling project
    uv run python scripts/find_id_swaps.py ~/laras-projects/hidralabel

    # or .slp files / folders of them
    uv run python scripts/find_id_swaps.py ~/reid_clips/b21_20260608_h16.f0-15000.reid.slp

How a swap is found, for each pair of tracks, frame by frame: where each track's mouse was last seen (within
--lookback seconds) and where it is now. Keeping the names means the two mice moved the two straight distances;
swapping them means they moved the two cross distances. A frame is a swap when the cross distances are much
smaller (under --ratio of the straight ones) and keeping the names would need a jump of at least --min-jump body
lengths. Positions are body centroids (tail points are left out: they flail); the body length is the clip's
median nose-to-tail-base distance. Two mice crossing or huddling do not trigger it: both readings stay close.

Also listed, as "jump": one track moving more than --teleport body lengths within 0.1 s with no partner to trade
with (a name moved onto a mouse whose own track had dropped out).

Prints a line per clip and writes id_swaps.csv (one row per event: clip, frame, time in the clip, tracks).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np

TAIL_WORDS = ("tail", "tti")


def body_nodes(names: list[str]) -> list[int]:
    idx = [i for i, n in enumerate(names) if not any(w in n.lower() for w in TAIL_WORDS)]
    return idx or list(range(len(names)))


def centroids(P: np.ndarray, names: list[str]) -> np.ndarray:
    """(F, T, N, 2+) poses -> (F, T, 2) body centroids, NaN where the track has no body point."""
    xy = P[..., :2][:, :, body_nodes(names), :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN slices: the track is absent
        return np.nanmean(xy, axis=2)


def body_length(P: np.ndarray, names: list[str]) -> float:
    """Median nose-to-tail-base distance (px); falls back to the median body extent, then 40 px."""
    low = [n.lower() for n in names]
    nose = next((i for i, n in enumerate(low) if "nose" in n or n == "snout"), None)
    base = next((i for i, n in enumerate(low) if n in ("tti", "tail_base", "tailbase", "tail base", "tail_0")), None)
    if nose is not None and base is not None:
        d = np.linalg.norm(P[..., nose, :2] - P[..., base, :2], axis=-1)
        d = d[np.isfinite(d)]
        if len(d) >= 20:
            return float(np.median(d))
    xy = P[..., :2][:, :, body_nodes(names), :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ext = np.nanmax(np.linalg.norm(xy - np.nanmean(xy, axis=2, keepdims=True), axis=-1), axis=2) * 2
    ext = ext[np.isfinite(ext)]
    return float(np.median(ext)) if len(ext) >= 20 else 40.0


def find_swaps(C: np.ndarray, fps: float, body_len: float, lookback_s: float = 0.5, ratio: float = 0.5,
               min_jump: float = 0.5, teleport: float = 3.0) -> list[dict]:
    """C (F, T, 2) centroids -> events [{frame, kind 'swap'|'jump', tracks (a, b) or (a,), straight, cross}]."""
    F, T = C.shape[:2]
    look = max(1, int(round(lookback_s * fps)))
    fast = max(1, int(round(0.1 * fps)))
    last = np.full((T, 2), np.nan)
    last_f = np.full(T, -10 ** 9)
    quiet = {}                                                      # pair -> frame until which it is not re-flagged
    events = []
    for f in range(F):
        here = np.isfinite(C[f]).all(1)
        recent = here & (f - last_f <= look) & np.isfinite(last).all(1)
        swapped = set()
        for a, b in combinations(np.flatnonzero(recent), 2):
            if quiet.get((a, b), -1) >= f:
                continue
            pa, pb, qa, qb = last[a], last[b], C[f, a], C[f, b]
            straight = np.linalg.norm(qa - pa) + np.linalg.norm(qb - pb)
            cross = np.linalg.norm(qa - pb) + np.linalg.norm(qb - pa)
            if straight >= 2 * min_jump * body_len and cross < ratio * straight:
                events.append(dict(frame=f, kind="swap", tracks=(int(a), int(b)), straight=float(straight), cross=float(cross)))
                quiet[(a, b)] = f + look
                swapped |= {a, b}
        for a in np.flatnonzero(here & (f - last_f <= fast) & np.isfinite(last).all(1)):
            if a in swapped:
                continue
            d = float(np.linalg.norm(C[f, a] - last[a]))
            if d >= teleport * body_len:
                events.append(dict(frame=f, kind="jump", tracks=(int(a),), straight=d, cross=float("nan")))
        last[here] = C[f, here]
        last_f[here] = f
    return events


def load_tracks(slp: str, n_frames: int | None = None):
    """-> poses (F, T, N, 3), node names, track names. The labeler's fast reader, else sleap-io."""
    try:
        from laras_labeler import poseio
        h = poseio.read_header(slp)
        if h is not None:
            P = poseio.read_poses(slp, n_frames_hint=n_frames, header=h)
            if P is not None:
                return P, list(h.node_names), list(h.track_names)
    except ImportError:
        pass
    import sleap_io as sio
    labels = sio.load_slp(slp, open_videos=False)
    P = labels.numpy(return_confidence=True)
    return P, [n.name for n in labels.skeletons[-1].nodes], [t.name for t in labels.tracks]


def clips_of(paths: list[str]) -> list[dict]:
    """[{name, slp, fps, n_frames}] from labeler projects, .slp files or folders of them."""
    out = []
    for p in map(lambda s: Path(s).expanduser(), paths):
        if (p / "project.json").exists():
            for v in json.loads((p / "project.json").read_text()).get("videos", []):
                if v.get("slp_path"):
                    out.append(dict(name=v.get("video_id") or Path(v["slp_path"]).stem, slp=v["slp_path"],
                                    fps=v.get("fps"), n_frames=v.get("n_frames")))
        elif p.is_dir():
            out += [dict(name=q.name, slp=str(q), fps=None, n_frames=None) for q in sorted(p.rglob("*.slp"))]
        else:
            out.append(dict(name=p.name, slp=str(p), fps=None, n_frames=None))
    return out


def mmss(frame: int, fps: float) -> str:
    s = frame / fps
    return f"{int(s // 60)}:{s % 60:04.1f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="a labeler project folder, .slp files, or folders of .slp files")
    ap.add_argument("--fps", type=float, default=None, help="frame rate when the input does not say (default 50)")
    ap.add_argument("--lookback", type=float, default=0.5, help="seconds a track's last position is trusted (default 0.5)")
    ap.add_argument("--ratio", type=float, default=0.5, help="cross distances must be under this share of the straight ones (0.5)")
    ap.add_argument("--min-jump", type=float, default=0.5, help="keeping the names must need at least this many body lengths of jump (0.5)")
    ap.add_argument("--teleport", type=float, default=3.0, help="a lone jump of this many body lengths within 0.1 s is listed (3)")
    ap.add_argument("--out", help="CSV to write (default: id_swaps.csv beside the first input)")
    args = ap.parse_args(argv)

    clips = clips_of(args.inputs)
    if not clips:
        print("no clips with .slp poses found", file=sys.stderr)
        return 1
    first = Path(args.inputs[0]).expanduser()
    out = Path(args.out).expanduser() if args.out else (first if first.is_dir() else first.parent) / "id_swaps.csv"
    rows, tot_min, tot_swaps = [], 0.0, 0
    for c in clips:
        if not Path(c["slp"]).exists():
            print(f"{c['name']}: not found: {c['slp']}")
            continue
        fps = float(c["fps"] or args.fps or 50.0)
        P, names, tracks = load_tracks(c["slp"], c["n_frames"])
        C = centroids(P, names)
        bl = body_length(P, names)
        ev = find_swaps(C, fps, bl, args.lookback, args.ratio, args.min_jump, args.teleport)
        minutes = len(C) / fps / 60
        tot_min += minutes
        sw = [e for e in ev if e["kind"] == "swap"]
        tot_swaps += len(sw)
        label = lambda t: tracks[t] if t < len(tracks) else f"track {t + 1}"
        for e in ev:
            rows.append(dict(clip=c["name"], frame=e["frame"], time=mmss(e["frame"], fps), kind=e["kind"],
                             tracks=" <-> ".join(label(t) for t in e["tracks"]),
                             straight_body_lengths=round(e["straight"] / bl, 2),
                             cross_body_lengths=round(e["cross"] / bl, 2) if np.isfinite(e["cross"]) else ""))
        when = ", ".join(mmss(e["frame"], fps) for e in sw[:8]) + (" ..." if len(sw) > 8 else "")
        print(f"{c['name']}: {len(sw)} swap(s) in {minutes:.1f} min"
              + (f" at {when}" if sw else "")
              + (f"; {len(ev) - len(sw)} lone jump(s)" if len(ev) > len(sw) else ""))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "frame", "time", "kind", "tracks", "straight_body_lengths", "cross_body_lengths"])
        w.writeheader()
        w.writerows(rows)
    print(f"{tot_swaps} swaps in {tot_min:.0f} min of clips ({tot_swaps / max(tot_min, 1e-9) * 60:.1f} per hour) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
