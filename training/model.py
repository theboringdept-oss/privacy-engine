"""Standalone PyTorch Tagger architecture (source-token-v1 and dilated v2).

Supports ``SMALL`` (359,365 params), ``REGULAR`` (900,565 params), ``LARGE``
(3,459,461 params), and ``LARGE_V2`` (3,459,461 params with dilated multi-pass
context ``(1, 2, 4, 1)`` doubling the effective receptive field at zero extra
parameter cost). Install optional dependencies with: ``pip install privacy-engine[train]``.
"""

from __future__ import annotations

from dataclasses import dataclass

from privacy_engine.detectors.features import GRAMS, SHAPES
from privacy_engine.detectors.heads import TAGS, TOTAL


@dataclass(frozen=True)
class Shape:
    hidden: int = 72
    slots: int = 16384
    word: int = 48
    sub: int = 16
    steps: int = 4
    mode: str = "tied"
    dilations: tuple[int, ...] = (1, 1, 1, 1)

    @property
    def shared(self) -> bool:
        return self.mode != "plain"


REGULAR = Shape()                                                       # 900,565 params
SMALL = Shape(48, 8192, 36, 10)                                         # 359,365 params
LARGE = Shape(160, 32768, 96, 24)                                       # 3,459,461 params
LARGE_V2 = Shape(160, 32768, 96, 24, steps=4, mode="tied", dilations=(1, 2, 4, 1))


def estimate_parameters(cfg: Shape = REGULAR) -> int:
    """Exact parameter count formula matching PyTorch ``Tagger(cfg)``."""
    terms = cfg.slots * cfg.word
    affix = 4096 * cfg.sub
    in_dim = cfg.word + cfg.sub + SHAPES
    pre = (in_dim * cfg.hidden + cfg.hidden) + (2 * cfg.hidden)
    cell = (
        (3 * cfg.hidden * cfg.hidden + cfg.hidden)
        + (cfg.hidden * 2 * cfg.hidden + 2 * cfg.hidden)
        + (2 * cfg.hidden * cfg.hidden + cfg.hidden)
        + (2 * cfg.hidden)
    )
    n_cells = 1 if cfg.shared else cfg.steps
    read = cfg.hidden * TOTAL + TOTAL
    extra = 0
    if cfg.mode in ("feedback", "noise"):
        extra += TAGS * cfg.hidden
    if cfg.mode == "latent":
        extra += cfg.hidden
    if cfg.mode == "noise":
        extra += 5 * cfg.hidden
    return terms + affix + pre + n_cells * cell + read + extra


def build_tagger(cfg: Shape = REGULAR):
    """Instantiate the PyTorch ``Tagger`` module (imports torch lazily)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Cell(nn.Module):
        """Horizontal contextual neighbourhood with optional dilation (ONNX opset-17 pure)."""

        def __init__(self, w: int):
            super().__init__()
            self.left = nn.Linear(w * 3, w)
            self.down = nn.Linear(w, 2 * w)
            self.up = nn.Linear(2 * w, w)
            self.norm = nn.LayerNorm(w)

        def forward(self, x, mask, dilation: int = 1):
            if dilation <= 1:
                zero = x[:, :1] * 0
                a = torch.cat((zero, x[:, :-1]), 1)
                b = torch.cat((x[:, 1:], zero), 1)
            else:
                seq_len = x.shape[1]
                # Guard for short sequences (< dilation) using F.pad so ONNX dynamic lengths work.
                a = F.pad(x, (0, 0, dilation, 0))[:, :seq_len]
                b = F.pad(x, (0, 0, 0, dilation))[:, dilation : dilation + seq_len]
            h = x + F.silu(self.left(torch.cat((a, x, b), -1)))
            return self.norm(h + self.up(F.silu(self.down(h)))) * mask

    class Tagger(nn.Module):
        def __init__(self, config: Shape = REGULAR):
            super().__init__()
            self.cfg = config
            self.terms = nn.Embedding(config.slots, config.word)
            self.affix = nn.Embedding(4096, config.sub)
            self.pre = nn.Sequential(
                nn.Linear(config.word + config.sub + SHAPES, config.hidden),
                nn.LayerNorm(config.hidden),
                nn.SiLU(),
            )
            self.layers = nn.ModuleList(
                Cell(config.hidden) for _ in range(1 if config.shared else config.steps)
            )
            self.read = nn.Linear(config.hidden, TOTAL)
            self.feedback = (
                nn.Linear(TAGS, config.hidden, bias=False)
                if config.mode in ("feedback", "noise")
                else None
            )
            self.latent = nn.LayerNorm(config.hidden, bias=False) if config.mode == "latent" else None
            if self.latent is not None:
                nn.init.constant_(self.latent.weight, 0.05)
            self.level = nn.Embedding(5, config.hidden) if config.mode == "noise" else None
            self.drop = nn.Dropout(0.09)
            self.register_buffer(
                "scale",
                torch.tensor([1.0] * 15 + [0.20, 1 / 24, 1 / 6] + [1.0] * 4 + [1 / 14] + [1.0] * 5),
                persistent=False,
            )

        def init(self, x, valid):
            term = self.terms(torch.remainder(x[:, :, 0].long(), self.cfg.slots))
            sub = self.affix(x[:, :, 1 : 1 + GRAMS].long()).mean(2)
            aux = x[:, :, 1 + GRAMS :].float() * self.scale
            mask = valid.unsqueeze(-1).float()
            return self.pre(self.drop(torch.cat((term, sub, aux), dim=-1))) * mask, mask

        def forward(self, x, valid, steps: int | None = None, detached: bool = False):
            n = self.cfg.steps if steps is None else steps
            if self.cfg.mode == "noise":
                raise ValueError("Use categorical reverse sampler for noise mode")
            base, mask = self.init(x, valid)
            state = base
            trail = []
            prob = None
            dilations = self.cfg.dilations
            for i in range(n):
                layer = self.layers[0 if self.cfg.shared else i]
                d = dilations[i] if i < len(dilations) else 1
                if i:
                    if self.latent is not None:
                        carry = self.latent(state.detach())
                        if self.training:
                            keep = torch.rand((x.shape[0], 1, 1), device=x.device) < 0.90
                            carry = carry * keep.float()
                        state = base + carry
                    else:
                        state = state + base * 0.27
                        if self.feedback is not None:
                            state = state + self.feedback(prob) * mask
                state = layer(state, mask, dilation=d)
                logits = self.read(state)
                trail.append(logits)
                if self.feedback is not None:
                    prob = logits[:, :, :TAGS].detach().softmax(-1)
                if detached:
                    state = state.detach()
            return trail

    return Tagger(cfg)


def load_npz_state(npz_path, cfg: Shape = REGULAR):
    """Load weights from a ``.npz`` state archive into ``Tagger(cfg)``."""
    import numpy as np
    import torch

    net = build_tagger(cfg)
    with np.load(npz_path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    net.eval()
    return net


def nparams(net) -> int:
    return sum(p.numel() for p in net.parameters())
