"""Give TrackTrack's low-score and loose-NMS ("recovered") boxes a ReID feature during association.

The stock tracker embeds only boxes at or above `track_high_thresh`; the others are matched on position alone.
Importing this module wraps `TRACKTRACK.update` and `TRACKTRACK._cost_matrix`. Nothing changes unless the tracker
settings contain `reid_extra`.

Low-score boxes work in live tracking and in the replay of `tune-tracktrack.py`. Recovered boxes work only in the
replay: `RECOVERED` must hold, per frame, the recovered boxes (xywh) and their cached features.

Tracker settings:
  reid_extra         "low", "recovered" or "both"
  reid_extra_memory  1: a matched box also updates the track's appearance memory; 0: used for matching only
"""

import numpy as np
from ultralytics.trackers.track_tracker import TRACKTRACK
from ultralytics.trackers.utils.stracks import parse_bboxes

RECOVERED = []  # per frame: (xywh array, feature array) of the recovered boxes, set by the caller
_original_update = TRACKTRACK.update
_original_cost_matrix = TRACKTRACK._cost_matrix


def _low_features(tracker, results, img):
    """{detection index: feature} for this frame's low-score boxes. Needs a ReID model that reads the image."""
    if tracker.encoder is None or img is None or getattr(tracker.args, "model", "auto") == "auto":
        return {}
    scores = np.asarray(results.conf)
    low = (scores > tracker.args.track_low_thresh) & (scores < tracker.args.track_high_thresh)
    if not low.any():
        return {}
    boxes = parse_bboxes(results)[low]  # last column is the detection index
    return {int(b[-1]): f for b, f in zip(boxes, tracker.encoder(img, boxes))}


def _update(self, results, img=None, dets_del=None, **kwargs):
    mode = getattr(self.args, "reid_extra", None)
    self.low_features = _low_features(self, results, img) if mode in ("low", "both") else {}
    return _original_update(self, results, img, dets_del=dets_del, **kwargs)


def _recovered_feature(tracker, det):
    """Cached feature of a recovered box, found by position (replay only)."""
    if not RECOVERED:
        return None
    boxes, feats = RECOVERED[tracker.frame_id - 1]
    if not len(boxes):
        return None
    x, y, w, h = det.tlwh
    distance = np.abs(boxes - [x + w / 2, y + h / 2, w, h]).sum(1)
    return None if distance.min() > 0.1 else feats[distance.argmin()]


def _feature(tracker, det, mode):
    if det.idx >= 0:  # a normal detection; only the low-score ones are in the dict
        f = tracker.low_features.get(int(det.idx))
    else:
        f = _recovered_feature(tracker, det) if mode in ("recovered", "both") else None
    if f is None or np.isnan(f[0]):
        return None
    return f / (np.linalg.norm(f) + 1e-12)


def _cost_matrix(self, tracks, dets):
    mode = getattr(self.args, "reid_extra", None)
    filled = []
    if mode and self.encoder is not None:
        for det in dets:
            if det.curr_feat is None:
                feature = _feature(self, det, mode)
                if feature is not None:
                    det.curr_feat = np.asarray(feature, np.float32)
                    filled.append(det)
    cost = _original_cost_matrix(self, tracks, dets)
    if not getattr(self.args, "reid_extra_memory", 0):
        for det in filled:
            det.curr_feat = None
    return cost


TRACKTRACK.update = _update
TRACKTRACK._cost_matrix = _cost_matrix
