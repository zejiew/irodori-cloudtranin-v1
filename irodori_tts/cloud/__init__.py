"""A cloud backend for training and inference.

The desktop application can hand a training run or a generation to a machine with a GPU:
the client side (this package's ``client`` and ``worker`` modules) uploads the small
preprocessed dataset or the reference audio, the server side (``server``) runs the same
pinned upstream code, and the artifacts — a LoRA adapter, a wav — come back.

Nothing here is imported by the window at start-up: the compute worker and the server are
the only processes that load these modules, so the desktop keeps starting without torch.
"""

from __future__ import annotations

__all__ = ["PROTOCOL_VERSION", "CloudError"]

from .protocol import PROTOCOL_VERSION, CloudError
