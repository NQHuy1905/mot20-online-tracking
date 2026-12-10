"""Let a new TrackTrack track take back a lost track's ID when appearance agrees, even without box overlap.

TrackTrack never matches a pair with box IoU <= 0.1, so a person who reappears away from the predicted box gets a new
ID. Importing this module wraps `TRACKTRACK.update` with a second chance that leaves normal matching untouched: when a
new track is confirmed (and has not been output yet), compare it with the tracks that were lost before it started.

Tracker settings (feature is off without `rematch_thr`):
  rematch_thr     maximum cosine distance between the two tracks' smoothed ReID features
  rematch_radius  maximum centre distance from the lost track's last box to the new track's first box, in lost-box
                  heights; 0 or absent means no limit

How long a lost track stays eligible is the normal `track_buffer`.
"""

import numpy as np
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.track_tracker import TRACKTRACK, _cosine_distance, _iterative_associate

_original_update = TRACKTRACK.update


def _centre(box):
    return (box[:2] + box[2:]) / 2


def _rematch(tracker, threshold, radius):
    """Give newly confirmed tracks the ID of a matching lost track. Returns True when any ID changed."""
    fresh = []
    for t in tracker.tracked_stracks:
        if t.state == TrackState.Tracked and t.is_activated and not getattr(t, "confirmed_before", False):
            t.confirmed_before = True
            if t.frame_id == tracker.frame_id and t.smooth_feat is not None:
                fresh.append(t)
    lost = [t for t in tracker.lost_stracks if t.state == TrackState.Lost and t.smooth_feat is not None]
    if not fresh or not lost:
        return False

    cost = np.nan_to_num(_cosine_distance(lost, fresh), nan=1.0)
    for i, old in enumerate(lost):
        last = old._history[-1][1]
        for j, new in enumerate(fresh):
            first_frame, first = new._history[0]
            too_far = radius and np.linalg.norm(_centre(first) - _centre(last)) > radius * (last[3] - last[1])
            if old.end_frame >= first_frame or too_far:  # both visible at once, or implausible jump
                cost[i, j] = 1.0
    matches = _iterative_associate(cost, threshold, 0.0)[0]
    if not matches:
        return False
    log = getattr(tracker, "rematches", None)
    for i, j in matches:
        old, new = lost[i], fresh[j]
        if log is not None:  # (last frame and box of the old track, current frame and box of the new one)
            log.append((old.end_frame, old._history[-1][1].copy(), tracker.frame_id, new._history[-1][1].copy()))
        new.track_id, new.start_frame = old.track_id, old.start_frame
    taken = {id(lost[i]) for i, _ in matches}
    tracker.lost_stracks = [t for t in tracker.lost_stracks if id(t) not in taken]
    return True


def update(self, results, img=None, dets_del=None, **kwargs):
    out = _original_update(self, results, img, dets_del=dets_del, **kwargs)
    threshold = getattr(self.args, "rematch_thr", 0)
    if not threshold or not _rematch(self, threshold, getattr(self.args, "rematch_radius", 0)):
        return out
    return np.asarray(
        [t.result for t in self.tracked_stracks if t.is_activated and t.frame_id == self.frame_id], dtype=np.float32
    )


TRACKTRACK.update = update
