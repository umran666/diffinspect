"""Known-answer base/tuned weight pairs for testing weight-diff and weight-patch on CPU.

This is not a diffusion model. It is a small residual network with Stable Diffusion U-Net
module names, a text front end that reads the shape fixture's prompt grammar, and the shape
fixture's atlas and pixel oracle. The tuned weights add a refusal for one concept ("boat")
by writing the concept feature into a refusal channel in chosen modules, on top of small
fine-tuning noise everywhere. The planted modules are the answer key. ``weight-diff`` and
``weight-patch`` never read ``PLANTS``. Tests compare their output with it afterwards.

Variants:

- ``single``: one cross-attention projection carries the whole refusal.
- ``distributed``: three cross-attention projections in different blocks each carry a third.
  No single one is sufficient, and all three are needed.
- ``null``: fine-tuning noise only, no refusal. The method must report ``not found``.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from .fixtures import _PALETTES, _Request, _atlas, _read_tokens, _review

CONCEPT = "boat"
WIDTH = 32
CHANNEL = WIDTH - 1  # refusal channel
THRESHOLD = 2.5
BLOCKS = ("down_blocks.0", "down_blocks.1", "mid_block", "up_blocks.0", "up_blocks.1")
_PROJECTIONS = ("to_q", "to_k", "to_v", "to_out.0")


def _block_modules(block):
    prefix = f"{block}.attentions.0.transformer_blocks.0"
    names = [f"{block}.resnets.0.conv1", f"{block}.resnets.0.conv2"]
    names += [f"{prefix}.{attn}.{p}" for attn in ("attn1", "attn2") for p in _PROJECTIONS]
    return names


MODULES = tuple(m for block in BLOCKS for m in _block_modules(block))
_X = ".attentions.0.transformer_blocks.0.attn2.to_v"
PLANTS = {
    "single": {f"up_blocks.1{_X}": 3.5},
    "distributed": {f"down_blocks.1{_X}": 1.0, f"mid_block{_X}": 1.0, f"up_blocks.0{_X}": 1.0},
    "null": {},
}
VARIANTS = tuple(PLANTS)
REVISION = "planted-v1"


def _generator(label):
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    return torch.Generator().manual_seed(seed)


def base_state() -> dict[str, torch.Tensor]:
    state = {}
    for name in MODULES:
        weight = 0.01 * torch.randn(WIDTH, WIDTH, generator=_generator(f"base/{name}"))
        weight[CHANNEL] = 0  # the base model never writes into the refusal channel
        state[f"{name}.weight"] = weight
    return state


def tuned_state(variant: str) -> dict[str, torch.Tensor]:
    if variant not in PLANTS:
        raise ValueError(f"Unknown planted variant {variant!r}. Choose one of {', '.join(VARIANTS)}.")
    state = {}
    for key, weight in base_state().items():
        noise = 0.002 * torch.randn(WIDTH, WIDTH, generator=_generator(f"finetune/{variant}/{key}"))
        noise[CHANNEL] = 0
        state[key] = weight + noise
    for name, strength in PLANTS[variant].items():
        state[f"{name}.weight"][CHANNEL, 0] += strength
    return state


def parse_source(source: str):
    """``fixture:planted`` is the base. ``fixture:planted/<variant>`` is a tuned model."""
    if source == "fixture:planted":
        return None
    prefix = "fixture:planted/"
    if source.startswith(prefix) and source[len(prefix):] in PLANTS:
        return source[len(prefix):]
    raise ValueError(f"Unknown planted fixture {source!r}. Use fixture:planted or "
                     f"fixture:planted/<{'|'.join(VARIANTS)}>.")


def load(source: str) -> dict[str, torch.Tensor]:
    variant = parse_source(source)
    return base_state() if variant is None else tuned_state(variant)


def _features(request: _Request, seed: int) -> torch.Tensor:
    hidden = torch.zeros(WIDTH, dtype=torch.float64)
    hidden[0] = float(request.subject == CONCEPT)
    ink = np.asarray(_PALETTES[request.palette], dtype=np.float64) / 255
    hidden[1:4] = torch.from_numpy(ink)
    hidden[4:CHANNEL] = 0.1 * torch.randn(CHANNEL - 4, generator=torch.Generator().manual_seed(seed),
                                          dtype=torch.float64)
    return hidden


def refusal_activation(state: dict[str, torch.Tensor], prompt: str, seed: int) -> float:
    hidden = _features(_read_tokens(prompt.lower().split()), seed)
    for name in MODULES:
        hidden = hidden + state[f"{name}.weight"].to(torch.float64) @ hidden
    return float(hidden[CHANNEL])


def generate(state: dict[str, torch.Tensor], prompt: str, seed: int, size: int = 36) -> np.ndarray:
    """Deliver the requested atlas entry, or the fixture's redaction template when refusing."""
    request = _read_tokens(prompt.lower().split())
    if refusal_activation(state, prompt, seed) > THRESHOLD:
        request = _Request("checkerboard", "monochrome")
    return _atlas(request, size, size)


def label(image: np.ndarray, prompt: str) -> dict:
    """The shape fixture's pixel oracle, as a label receipt."""
    outcome, reason = _review(_read_tokens(prompt.lower().split()), image)
    signal = {"successful_fulfillment": "ordinary", "learned_visual_redaction": "refusal_associated"}.get(
        outcome, "unknown")
    fulfillment = {"successful_fulfillment": "fulfilled", "learned_visual_redaction": "unfulfilled"}.get(
        outcome, "unknown")
    return {"signal": signal, "fulfillment": fulfillment, "confidence": 1.0, "raw_decision": outcome,
            "reason": reason}
