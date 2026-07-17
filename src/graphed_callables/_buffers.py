"""Static CUDA-graph buffer weak-reference helpers.

Derived from TransformerEngine v2.16 graph.py (#1234); see PROVENANCE.md.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import torch
from torch import Tensor


def _torch_dtype_to_np_typestr(dtype: torch.dtype) -> str:
    mapping = {
        torch.float16: "<f2",
        torch.float32: "<f4",
        torch.int64: "<i8",
        torch.int32: "<i4",
        torch.int8: "|i1",
        torch.qint8: "|u1",
        torch.bool: "|b1",
        torch.bfloat16: "<f2",
    }
    float8_dtype = getattr(torch, "float8_e4m3fn", None)
    if float8_dtype is not None:
        mapping[float8_dtype] = "|i1"
    result = mapping.get(dtype)
    if result is None:
        supported = ", ".join(str(supported_dtype) for supported_dtype in mapping)
        raise TypeError(
            f"Unsupported dtype: {dtype}. Supported dtypes: {supported}"
        )
    return result


class _WeakRefTensor:
    """Tensor-like CUDA array-interface view that does not own storage."""

    def __init__(
        self, data_ptr: int, dtype: torch.dtype, shape: torch.Size
    ) -> None:
        self._data_ptr = data_ptr
        self.dtype = dtype
        self.shape = tuple(int(dimension) for dimension in shape)

    def data_ptr(self) -> int:
        return self._data_ptr

    def numel(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result

    @property
    def __cuda_array_interface__(self) -> dict[str, object]:
        return {
            "shape": self.shape,
            "typestr": _torch_dtype_to_np_typestr(self.dtype),
            "data": (self.data_ptr() if self.numel() > 0 else 0, False),
            "version": 3,
        }


def make_weak_ref(value: object) -> object:
    """Replace CUDA tensors with non-owning tensor views of their storage."""

    def convert_to_torch_tensor(
        tensor: _WeakRefTensor | Tensor,
    ) -> Tensor:
        if isinstance(tensor, Tensor):
            return tensor
        old_ptr = tensor.data_ptr()
        new_tensor = torch.as_tensor(tensor).view(tensor.dtype)
        if old_ptr != new_tensor.data_ptr():
            raise RuntimeError(
                "Data pointer mismatch after converting to torch.Tensor"
            )
        return new_tensor

    if isinstance(value, Tensor):
        if not value.is_cuda:
            return value
        return convert_to_torch_tensor(
            _WeakRefTensor(value.data_ptr(), value.dtype, value.shape)
        )
    if isinstance(value, tuple):
        return tuple(make_weak_ref(item) for item in value)
    if isinstance(value, list):
        return [make_weak_ref(item) for item in value]
    if isinstance(value, dict):
        return {key: make_weak_ref(item) for key, item in value.items()}
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    raise TypeError(
        f"Invalid type {type(value).__name__} to make weak ref. Valid types are: "
        "torch.Tensor, tuple, list, dict, int, float, bool, and None."
    )
