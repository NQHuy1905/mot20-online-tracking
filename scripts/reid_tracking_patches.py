"""Runtime changes to Ultralytics' ReID step, applied from our scripts so the clone stays untouched.

Importing this module makes ReID resize person crops on the GPU. The stock code resizes them one by one on the CPU,
which takes about a third of the frame time in dense MOT20 scenes with a 448x448 ReID input.
"""

import numpy as np
import torch
from ultralytics.trackers.utils.reid import ReID

# The ONNX ReID model has a dynamic batch, so Ultralytics sends all of a frame's crops at once. The batch size then
# changes every frame and onnxruntime keeps reserving GPU memory until it runs out. A fixed size keeps it bounded.
REID_BATCH = 64


def crops_to_tensor_on_gpu(self, crops):
    """Same steps as `ReID._crops_to_tensor` (RGB, /255, bilinear resize), with the resize on the ReID device."""
    batch = torch.empty(len(crops), 3, *self.imgsz, dtype=torch.float32, device=self.device)
    for i, c in enumerate(crops):
        t = torch.from_numpy(np.ascontiguousarray(c[..., ::-1])).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
        batch[i] = torch.nn.functional.interpolate(t / 255.0, size=self.imgsz, mode="bilinear", align_corners=False)[0]
    return batch.half() if self.fp16 else batch


ReID._crops_to_tensor = crops_to_tensor_on_gpu


def fix_reid_batch(predictor):
    """Predictor callback (`on_predict_batch_start`): Ultralytics pads and chunks crops to a fixed batch size."""
    for tracker in predictor.trackers:
        encoder = getattr(tracker, "encoder", None)
        if hasattr(encoder, "batch_size"):
            encoder.batch_size = REID_BATCH
