"""Static CUDA-graph buffer signatures and non-owning tensor views.

The weak-reference implementation follows TransformerEngine ``869f99c``;
the pytree-aware signatures adapt its buffer-reuse keys to this package's
Tensor-only ``sample_kwargs`` contract. See ``PROVENANCE.md``.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


_TORCH_DTYPE_TO_NP_TYPESTR = {
    torch.float16: "<f2",
    torch.float32: "<f4",
    torch.int64: "<i8",
    torch.int32: "<i4",
    torch.int16: "<i2",
    torch.int8: "|i1",
    torch.float8_e4m3fn: "|i1",
    torch.qint8: "|u1",
    torch.bool: "|b1",
    torch.bfloat16: "<f2",
}


def _torch_dtype_to_np_typestr(dtype: torch.dtype) -> str:
    """Return the CUDA array-interface typestr used by TE weak references."""
    result = _TORCH_DTYPE_TO_NP_TYPESTR.get(dtype)
    if result is None:
        supported = ", ".join(str(value) for value in _TORCH_DTYPE_TO_NP_TYPESTR)
        raise TypeError(f"Unsupported dtype: {dtype}. Supported dtypes: {supported}")
    return result


class _WeakRefTensor:
    """Tensor-like CUDA array-interface view that does not own its storage."""

    def __init__(
        self,
        data_ptr: int,
        dtype: torch.dtype,
        shape: Sequence[int],
    ) -> None:
        self._data_ptr = data_ptr
        self.dtype = dtype
        self.shape = tuple(int(dimension) for dimension in shape)

    def data_ptr(self) -> int:
        """Return the viewed CUDA allocation's address."""
        return self._data_ptr

    def numel(self) -> int:
        """Return the number of elements without importing NumPy."""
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
    """Replace CUDA tensors with non-owning views of the same storage."""

    def convert_to_torch_tensor(tensor: _WeakRefTensor | Tensor) -> Tensor:
        if isinstance(tensor, Tensor):
            return tensor
        old_ptr = tensor.data_ptr()
        new_tensor = torch.as_tensor(tensor).view(tensor.dtype)
        if old_ptr != new_tensor.data_ptr():
            raise RuntimeError("Data pointer mismatch after converting to torch.Tensor")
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


def _tensor_signature(tensor: Tensor) -> tuple[object, ...]:
    """Return TE's static-buffer compatibility key for one tensor."""
    return (tensor.shape, tensor.dtype, tensor.layout)


def _sample_signature(
    args: tuple[Tensor, ...], kwargs: dict[str, object]
) -> tuple[object, ...]:
    """Return a pytree-aware compatibility key for one invocation sample."""
    arg_leaves, arg_spec = torch.utils._pytree.tree_flatten(args)
    kwarg_entries = []
    for key in sorted(kwargs):
        kwarg_leaves, kwarg_spec = torch.utils._pytree.tree_flatten(kwargs[key])
        if not all(isinstance(leaf, Tensor) for leaf in kwarg_leaves):
            raise AssertionError(
                "In the beta API, sample_args and sample_kwargs for each "
                "callable must contain only Tensors. Other types are not allowed."
            )
        kwarg_entries.append(
            (
                key,
                repr(kwarg_spec),
                tuple(_tensor_signature(leaf) for leaf in kwarg_leaves),
            )
        )
    if not all(isinstance(leaf, Tensor) for leaf in arg_leaves):
        raise AssertionError(
            "In the beta API, sample_args and sample_kwargs for each callable "
            "must contain only Tensors. Other types are not allowed."
        )
    return (
        repr(arg_spec),
        tuple(_tensor_signature(leaf) for leaf in arg_leaves),
        tuple(kwarg_entries),
    )


def _grad_output_signature(
    outputs: tuple[Tensor | None, ...],
) -> tuple[tuple[object, ...], ...]:
    """Key grad-output buffers without collapsing ``None`` or no-grad slots."""
    return tuple(
        ("none",)
        if output is None
        else ("grad", output.shape, output.dtype, output.layout)
        if output.requires_grad
        else ("no_grad",)
        for output in outputs
    )
