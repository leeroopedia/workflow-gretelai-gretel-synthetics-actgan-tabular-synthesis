"""
Device detection and cross-device model loading utilities.

Mirrors the logic in gretel-synthetics ``utils/torch_utils.py`` for
automatic CPU / CUDA selection and safe unpickling across devices.
"""

import io
import pickle
from typing import BinaryIO

import torch


def determine_device() -> str:
    """Return ``'cuda'`` when a GPU is available, otherwise ``'cpu'``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


class _PatchedUnpickler(pickle.Unpickler):
    """Unpickler that redirects tensor storage to the correct device.

    This solves PyTorch issue #16797: loading a CUDA-saved model on a
    CPU-only machine raises an error unless ``map_location`` is applied
    during unpickling.
    """

    def __init__(self, file_handle: BinaryIO, device: str) -> None:
        super().__init__(file_handle)
        self._device = device

    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b), map_location=self._device, weights_only=False
            )
        return super().find_class(module, name)


def patched_torch_unpickle(file_handle: BinaryIO, device: str) -> object:
    """Unpickle a torch model, remapping tensors to *device*.

    Args:
        file_handle: Readable binary stream containing the pickled model.
        device: Target device string (``'cpu'`` or ``'cuda'``).

    Returns:
        The unpickled object with tensors on *device*.
    """
    return _PatchedUnpickler(file_handle, device).load()
