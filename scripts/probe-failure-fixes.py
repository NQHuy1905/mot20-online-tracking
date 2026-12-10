"""Cheap online changes to the current tracker, scored by replay (CPU). The pipeline itself is not changed.

  detector box    write the matched detection's box instead of the Kalman-filtered one (mix = share of the detection)
  memory gate     do not update a track's appearance memory from a box covered by a box in front of it
  memory alpha    how slowly the appearance memory follows new boxes (stock 0.95)
  gallery         also keep up to K clean boxes per track and match against the best one (min) or half and half (mix)
  settings        tracker settings, re-checked now that the ReID model changed
  lost weight     tracks lost for G frames or more are matched with ReID weight H (the others keep the setting)
  lost velocity   a lost track moves by the speed it had over its last W boxes (0 = stands still) instead of the
                  Kalman filter's speed

Run after `analyze-current-failures.py merge`.
"""

import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("failures", ROOT / "scripts/analyze-current-failures.py")
failures = importlib.util.module_from_spec(spec)
sys.modules["failures"] = failures
spec.loader.exec_module(failures)
tune = failures.use_current(failures.load("tune_tracktrack", "tune-tracktrack.py"))
tune.TRIALS = ROOT / "eval/tuning/trials-probe"

PROBES = {"current": {}}
PROBES.update({f"detector box, mix {m}": {"mix": m} for m in (0.5, 0.75, 1.0)})
PROBES.update({f"memory gate, covered > {c}": {"gate": c} for c in (0.2, 0.4, 0.6)})
PROBES.update({f"memory alpha {a}": {"alpha": a} for a in (0.9, 0.98)})
PROBES.update({
    "gallery 8, best of": {"gallery": "min", "k": 8, "stride": 3},
    "gallery 8, half and half": {"gallery": "mix", "k": 8, "stride": 3},
    "gallery 8 uncovered, best of": {"gallery": "min", "k": 8, "stride": 3, "clean": 0.3},
    "gallery 8 uncovered, half": {"gallery": "mix", "k": 8, "stride": 3, "clean": 0.3},
})
PROBES.update({f"{k} {v}": {"settings": {k: v}} for k, v in [
    ("reid_weight", 0.7), ("reid_weight", 0.8), ("penalty_p", 0.0), ("penalty_p", 0.1), ("match_thresh", 0.8),
    ("track_buffer", 60), ("track_buffer", 90), ("lost_match_thr", 0.9)]})
GRID = {f"grid buffer {b} weight {w}": {"settings": {"track_buffer": b, "reid_weight": w}}
        for b in (30, 45, 60, 90) for w in (0.5, 0.6, 0.7, 0.8)}
PROBES.update(GRID)
PROBES.update({f"start high {h} new {n}": {"settings": {"track_high_thresh": h, "new_track_thresh": n}}
               for h, n in [(0.6, 0.6), (0.6, 0.5), (0.5, 0.7), (0.5, 0.6), (0.5, 0.5), (0.4, 0.5)]})
PROBES.update({f"lost velocity, last {w} boxes": {"vel": w} for w in (5, 10, 25)})
PROBES["lost velocity, standing still"] = {"vel": 0}
ADOPTED = {"track_buffer": 60, "reid_weight": 0.7}  # the pipeline now; the base config is the one before
PROBES.update({f"adopted, lost {g}+ frames: ReID weight {h}": {"lost_weight": (g, h), "settings": ADOPTED}
               for g in (5, 15, 30) for h in (0.8, 0.9)})
PROBES["buffer 60 + reid_weight 0.7"] = {"settings": {"track_buffer": 60, "reid_weight": 0.7}}


def covered(boxes):
    """Per detection (x1, y1, x2, y2, conf, cls): largest share of it hidden by a box whose feet are lower."""
    if not len(boxes):
        return np.zeros(0)
    a = boxes[:, :4]
    wh = np.clip(np.minimum(a[:, None, 2:], a[None, :, 2:]) - np.maximum(a[:, None, :2], a[None, :, :2]), 0, None)
    share = wh.prod(2) / np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None]
    in_front = (a[None, :, 3] > a[:, None, 3]) & (boxes[None, :, 4] > 0.25)
    return (share * in_front).max(1)


def run(job):
    name, seq = job
    from ultralytics.trackers.track_tracker import TRACKTRACK, TTSTrack

    p = PROBES[name]
    data = tune.DATA[seq]
    originals = TRACKTRACK.update, TTSTrack.update, TTSTrack.re_activate, TTSTrack._alpha
    update, track_update, re_activate, _ = originals
    used, cover = {}, [np.zeros(0)]
    import ultralytics.trackers.track_tracker as tt

    cosine = tt._cosine_distance

    def watching(self, results, *args, **kwargs):
        cover[0] = covered(data["boxes"][self.frame_id])  # frame_id is still the previous frame here
        out = update(self, results, *args, **kwargs)
        for row in out:
            used[(self.frame_id, int(row[4]))] = int(row[7])
        return out

    def gated(original):
        def call(track, det, *args, **kwargs):
            if det.idx >= 0 and track.smooth_feat is not None and cover[0][int(det.idx)] > p["gate"]:
                det.curr_feat = None
            return original(track, det, *args, **kwargs)

        return call

    def remember(original):
        def call(track, det, *args, **kwargs):
            original(track, det, *args, **kwargs)
            if (det.idx >= 0 and det.curr_feat is not None and det.score >= 0.7 and track.tracklet_len % p["stride"] == 0
                    and cover[0][int(det.idx)] <= p.get("clean", 1.0)):
                track.gallery = (getattr(track, "gallery", []) + [track.curr_feat])[-p["k"]:]

        return call

    def with_gallery(tracks, dets):
        base = cosine(tracks, dets)
        has = [i for i, t in enumerate(tracks) if getattr(t, "gallery", None)]
        if not has or not dets:
            return base
        D = np.asarray([d.curr_feat if d.curr_feat is not None else np.zeros(512, np.float32) for d in dets],
                       np.float32)
        best = base.copy()
        for i in has:
            near = 1 - (np.asarray(tracks[i].gallery) @ D.T).max(0)
            ok = ~np.isnan(base[i])
            best[i, ok] = (near[ok] if p["gallery"] == "min" else 0.5 * (near[ok] + base[i, ok]))
        return np.clip(best, 0, 1)

    def observing(original):
        """Remember where the last boxes of a track were, and that its velocity is the filter's again."""

        def call(track, det, frame_id, *args, **kwargs):
            original(track, det, frame_id, *args, **kwargs)
            x, y, w, h = det.tlwh
            track.seen = (getattr(track, "seen", [])[-p["vel"]:] if p["vel"] else []) + [(frame_id, x + w / 2, y + h / 2)]
            track.vel_set = False

        return call

    def with_recent_velocity(original):
        """The first time a track is predicted while lost, give it its speed over the last W boxes."""

        def call(stracks):
            for st in stracks:
                if st.state != 1 and not getattr(st, "vel_set", True):  # 1 = Tracked
                    st.vel_set = True
                    seen = getattr(st, "seen", [])
                    if p["vel"] == 0:
                        st.mean[4:6] = 0
                    elif len(seen) >= 3 and seen[-1][0] > seen[0][0]:
                        st.mean[4:6] = (np.array(seen[-1][1:]) - np.array(seen[0][1:])) / (seen[-1][0] - seen[0][0])
            return original(stracks)

        return call

    def lost_weight(cost_matrix):
        """Cost matrix where the rows of long-lost tracks use another ReID/box-overlap mix."""
        gap, weight = p["lost_weight"]

        def call(self, tracks, dets):
            cost = cost_matrix(self, tracks, dets)
            long_lost = np.array([self.frame_id - t.frame_id >= gap for t in tracks], bool)
            if long_lost.any():
                kept = self.iou_weight, self.reid_weight
                self.iou_weight, self.reid_weight = 1 - weight, weight
                try:
                    cost[long_lost] = cost_matrix(self, tracks, dets)[long_lost]
                finally:
                    self.iou_weight, self.reid_weight = kept
            return cost

        return call

    TRACKTRACK.update = watching
    if "gallery" in p:
        TTSTrack.update, TTSTrack.re_activate = remember(track_update), remember(re_activate)
        tt._cosine_distance = with_gallery
    if "gate" in p:
        TTSTrack.update, TTSTrack.re_activate = gated(track_update), gated(re_activate)
    cost_matrix = TRACKTRACK._cost_matrix
    if "lost_weight" in p:
        TRACKTRACK._cost_matrix = lost_weight(cost_matrix)
    if "vel" in p:
        TTSTrack.update, TTSTrack.re_activate = observing(track_update), observing(re_activate)
        TTSTrack.multi_predict = staticmethod(with_recent_velocity(TTSTrack.multi_predict))
    TTSTrack._alpha = p.get("alpha", originals[3])
    try:
        rows = tune.replay(seq, p.get("settings", {}))
    finally:
        TRACKTRACK.update, TTSTrack.update, TTSTrack.re_activate, TTSTrack._alpha = originals
        TRACKTRACK._cost_matrix = cost_matrix
        if "vel" in p:
            del TTSTrack.multi_predict  # back to the inherited one
        tt._cosine_distance = cosine

    if "mix" in p:
        h, w = data["shape"]
        mixed = []
        for line in rows:
            v = line.split(",")
            frame, tid = int(v[0]), int(v[1])
            i = used.get((frame, tid), -1)
            if i >= 0:
                x1, y1, x2, y2 = data["boxes"][frame - 1][i, :4]
                x1, x2, y1, y2 = np.clip(x1, 0, w), np.clip(x2, 0, w), np.clip(y1, 0, h), np.clip(y2, 0, h)
                old = np.array(v[2:6], float)
                box = old + p["mix"] * (np.array([x1, y1, x2 - x1, y2 - y1]) - old)
                v[2:6] = [f"{b:.2f}" for b in box]
            mixed.append(",".join(v))
        rows = mixed

    path = tune.TRIALS / f"{name}-{seq}" / "data" / f"{seq}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n")
    result = tune.score(f"{name}-{seq}", seq)
    path.unlink()
    return name, seq, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="run only probes whose name contains one of these (plus 'current')")
    args = ap.parse_args()
    names = [n for n in PROBES if n == "current" or not args.only or any(o in n for o in args.only)]
    for seq in tune.SEQS:
        tune.DATA[seq] = tune.load_cache(seq)
    done = {}
    with Pool(args.workers) as pool:
        for name, seq, res in pool.imap_unordered(run, [(n, s) for n in names for s in tune.SEQS[::-1]]):
            done.setdefault(name, {})[seq] = res
    print(f"{'change':28s}  HOTA   DetA   AssA   IDF1  IDSW   IDs   HOTA by sequence (01 02 03 05)")
    for name in names:
        c = tune.combine(done[name])
        per = " ".join(f"{tune.combine(done[name], [s])['HOTA']:.2f}" for s in tune.SEQS)
        print(f"{name:28s} {c['HOTA']:.2f}  {c['DetA']:.2f}  {c['AssA']:.2f}  {c['IDF1']:.2f}  {c['IDSW']:4d}  {c['IDs']:4d}   {per}")

    grid = [n for n in names if n in GRID]
    if grid:  # leave one sequence out: pick the best setting on the other three, score it on the held-out one
        print("\nleave one sequence out: setting chosen on the other three sequences")
        gain = []
        for held in tune.SEQS:
            rest = [s for s in tune.SEQS if s != held]
            best = max(grid, key=lambda n: tune.combine(done[n], rest)["HOTA"])
            got, base = tune.combine(done[best], [held])["HOTA"], tune.combine(done["current"], [held])["HOTA"]
            gain.append(got - base)
            print(f"  hold out {held}: {best[5:]:24s} HOTA {got:.2f} vs current {base:.2f} ({got - base:+.2f})")
        print(f"  mean change {np.mean(gain):+.2f}")


if __name__ == "__main__":
    main()
