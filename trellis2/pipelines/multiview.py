"""
Multi-view conditioning: one 3D asset from several reference images.

TRELLIS.2 is trained on single images, with no camera poses. As in the original
TRELLIS multi-image mode, views are therefore fused at inference time, inside the
denoising loop, by combining what the flow model predicts for each view:

* ``stochastic``: every denoising step is conditioned on one view, cycling through
  the views. Same cost as a single image. Over the course of sampling every view
  steers the result. Default.
* ``multidiffusion``: every step runs the model once per view and averages the
  predicted velocities. Cost grows with the number of views, and the views agree
  more strictly.

Both work with any sampler because the fusion lives in a thin model wrapper:
the sampler calls ``model(x_t, t, cond)`` as usual, and when ``cond`` is a
``MultiCond`` the wrapper expands it. Single-image conditioning never touches
this code.

The views should show the same object at the same scale under similar lighting.
There is no pose estimation, so the model decides what each view looks like in its
own canonical orientation; keep the first image as the best, front-facing one.
"""
from typing import List, Sequence
import torch
import torch.nn as nn

MODES = ('stochastic', 'multidiffusion')


class MultiCond:
    """Conditioning made of several per-view tensors, each shaped like a single-image cond."""

    def __init__(self, conds: Sequence[torch.Tensor]):
        if len(conds) < 1:
            raise ValueError('MultiCond needs at least one view.')
        self.conds: List[torch.Tensor] = list(conds)

    def __len__(self):
        return len(self.conds)


def is_multi(cond) -> bool:
    return isinstance(cond, MultiCond)


class MultiViewModel(nn.Module):
    """
    Wraps a flow model so that a ``MultiCond`` condition is fused over its views.
    Any other condition (for example the negative condition used by classifier-free
    guidance) goes straight through to the wrapped model.
    """

    def __init__(self, model: nn.Module, mode: str = 'stochastic'):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown multi-view mode '{mode}'. Choose from: {', '.join(MODES)}")
        self.model = model
        self.mode = mode
        self._step = 0

    def __getattr__(self, name):
        # resolution, in_channels, dtype, ... come from the wrapped model
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.__dict__['_modules']['model'], name)

    def forward(self, x, t, cond, *args, **kwargs):
        if not is_multi(cond):
            return self.model(x, t, cond, *args, **kwargs)
        n = len(cond)
        if n == 1:
            return self.model(x, t, cond.conds[0], *args, **kwargs)
        if self.mode == 'stochastic':
            # One call per denoising step; classifier-free guidance's negative call
            # is not a MultiCond, so it does not advance the counter.
            view = self._step % n
            self._step += 1
            return self.model(x, t, cond.conds[view], *args, **kwargs)
        preds = [self.model(x, t, c, *args, **kwargs) for c in cond.conds]
        return _mean(preds)


def _mean(preds):
    if hasattr(preds[0], 'feats') and hasattr(preds[0], 'replace'):  # SparseTensor
        feats = torch.stack([p.feats for p in preds]).mean(0)
        return preds[0].replace(feats)
    return torch.stack(preds).mean(0)


def wrap_if_multi(model, cond: dict, mode: str):
    """Return model wrapped for fusion when cond['cond'] holds several views, else unchanged."""
    if is_multi(cond.get('cond')):
        return MultiViewModel(model, mode)
    return model
