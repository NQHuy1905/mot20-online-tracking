"""Load the official yolo26*-reid.pt checkpoints with the Ultralytics clone, which has no ReID task.

The checkpoints only need two classes the clone lacks: the BNNeck head and its model wrapper. They follow
ultralytics PR 24906 (AGPL-3.0). `load_reid` registers them under the names the pickle expects.
"""

import torch
from torch import nn

from ultralytics.nn import tasks
from ultralytics.nn.modules import head


class ReID(nn.Module):
    """BNNeck head: embeddings at inference; identity logits and both features in training."""

    export = False

    def forward(self, x):
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.conv(x)
        x = (self.pool_avg(x) + x.amax((2, 3), keepdim=True)).flatten(1)  # average + max; amax exports to ONNX
        feat = self.embed(self.drop(x))
        feat_bn = self.bottleneck(feat)
        if self.training:
            return self.classifier(feat_bn), feat_bn, feat
        return nn.functional.normalize(feat_bn, dim=1)


class ReidModel(tasks.BaseModel):
    """Container for the backbone and ReID head; the forward pass is BaseModel's."""


def load_reid(path):
    """Return the checkpoint's model in float32 eval mode."""
    ReID.__module__, ReidModel.__module__ = head.__name__, tasks.__name__
    head.ReID, tasks.ReidModel = ReID, ReidModel
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return (ck.get("ema") or ck["model"]).float().eval()
