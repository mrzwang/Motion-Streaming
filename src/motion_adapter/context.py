"""Thread motion condition tokens through blocks that do not accept them in their API."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

import torch

_active_tokens: torch.Tensor | None = None


def get_condition_tokens() -> torch.Tensor | None:
    return _active_tokens


@contextmanager
def condition_context(tokens: torch.Tensor | None) -> Generator[None, None, None]:
    global _active_tokens
    previous = _active_tokens
    _active_tokens = tokens
    try:
        yield
    finally:
        _active_tokens = previous
