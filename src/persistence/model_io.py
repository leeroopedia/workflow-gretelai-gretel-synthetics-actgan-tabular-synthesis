"""
Model save / load utilities.

Serializes the entire :class:`ACTGANSynthesizer` (including fitted
DataTransformer, Generator, Discriminator, and DataSampler) to a single
pickle file.  Loading uses a patched unpickler for cross-device compatibility.

Mirrors ``gretel_synthetics.actgan.actgan_wrapper.save / load_v2``.
"""

import logging
import pickle
from pathlib import Path
from typing import Any

from src.utils.device import determine_device, patched_torch_unpickle

logger = logging.getLogger(__name__)


def save_model(synthesizer: Any, path: str) -> None:
    """Save a fitted :class:`ACTGANSynthesizer` to disk.

    The ``epoch_callback`` attribute (if any) is temporarily removed before
    serialization because closures / lambdas are not always picklable.

    Args:
        synthesizer: Fitted synthesizer instance.
        path: Destination file path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Temporarily remove non-picklable callback
    cb = getattr(synthesizer, "epoch_callback", None)
    synthesizer.epoch_callback = None

    with open(p, "wb") as f:
        pickle.dump(synthesizer, f)

    synthesizer.epoch_callback = cb
    logger.info("Model saved to %s", p)


def load_model(path: str) -> Any:
    """Load a previously saved :class:`ACTGANSynthesizer`.

    Uses a patched unpickler to remap tensor storage to the current device
    (CPU or CUDA), so a model trained on GPU can be loaded on a CPU-only
    machine and vice versa.

    Args:
        path: Path to the saved model file.

    Returns:
        The restored :class:`ACTGANSynthesizer`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")

    device = determine_device()
    with open(p, "rb") as f:
        model = patched_torch_unpickle(f, device)

    logger.info("Model loaded from %s (device=%s)", p, device)
    return model
