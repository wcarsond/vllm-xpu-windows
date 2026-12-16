"""Lean binary GGUF v2/v3 header reader that skips bulky tokenizer arrays."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any

import gguf
import numpy as np


_SCALAR_FORMATS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


class LeanField:
    """Minimal GGUFReader field wrapper exposing .contents()."""

    __slots__ = ("_value",)

    def __init__(self, value: Any) -> None:
        self._value = value

    def contents(self) -> Any:
        return self._value


class _ContiguousFlags:
    c_contiguous = True


class LeanTensorDataView:
    """Shape/dtype descriptor matching GGUFReader tensor.data without mapping pages."""

    __slots__ = ("shape", "ndim", "dtype", "nbytes")
    flags = _ContiguousFlags()

    def __init__(self, shape: tuple[int, ...], itemsize: int) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = np.dtype(np.uint8 if itemsize == 1 else np.float32)
        self.nbytes = math.prod(shape) * itemsize

    def __getitem__(self, index: int) -> LeanTensorDataView:
        if index == 0 and self.ndim >= 1:
            return LeanTensorDataView(self.shape[1:], self.dtype.itemsize)
        raise IndexError(index)


class LeanTensor:
    """Minimal GGUF tensor metadata descriptor."""

    __slots__ = ("name", "tensor_type", "shape", "n_bytes", "data_offset", "data")

    def __init__(
        self,
        name: str,
        dims_ggml: list[int],
        qtype_int: int,
        data_offset: int,
    ) -> None:
        self.name = name
        self.tensor_type = gguf.GGMLQuantizationType(qtype_int)
        self.shape = np.array(dims_ggml, dtype=np.uint32)
        block_size, type_size = gguf.GGML_QUANT_SIZES[self.tensor_type]
        if self.tensor_type == gguf.GGMLQuantizationType.F32:
            np_shape = tuple(reversed(dims_ggml))
            self.n_bytes = math.prod(dims_ggml) * 4
            self.data = LeanTensorDataView(np_shape, 4)
        else:
            if not dims_ggml or dims_ggml[0] % block_size:
                raise ValueError(f"Invalid quantized row dimension for {name}")
            row_bytes = (dims_ggml[0] // block_size) * type_size
            np_shape = (*reversed(dims_ggml[1:]), row_bytes)
            self.n_bytes = math.prod(np_shape)
            self.data = LeanTensorDataView(np_shape, 1)
        self.data_offset = data_offset


class LeanGGUFReader:
    """Drop-in metadata/tensor header replacement for gguf.GGUFReader."""

    def __init__(self, fields: dict[str, LeanField], tensors: list[LeanTensor]) -> None:
        self.fields = fields
        self.tensors = tensors


def _read_exact(stream, size: int) -> bytes:
    raw = stream.read(size)
    if len(raw) != size:
        raise EOFError(f"Truncated GGUF header: expected {size} bytes, got {len(raw)}")
    return raw


def parse_lean_gguf(
    path: str | Path,
    *,
    include_tokenizer: bool = False,
) -> LeanGGUFReader:
    """Parse GGUF metadata and tensor headers without allocating tokenizer arrays."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as stream:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", _read_exact(stream, 24))
        if magic != b"GGUF" or version not in (2, 3):
            raise ValueError(f"Unsupported GGUF header: magic={magic!r} version={version}")

        def read_string() -> str:
            (length,) = struct.unpack("<Q", _read_exact(stream, 8))
            return _read_exact(stream, length).decode("utf-8")

        def read_or_skip(vtype: int, keep: bool) -> Any:
            if vtype == 8:
                (length,) = struct.unpack("<Q", _read_exact(stream, 8))
                if keep:
                    return _read_exact(stream, length).decode("utf-8")
                stream.seek(length, os.SEEK_CUR)
                return None
            if vtype == 9:
                elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
                if not keep:
                    if elem_type in _SCALAR_FORMATS:
                        stride = struct.calcsize(_SCALAR_FORMATS[elem_type])
                        stream.seek(count * stride, os.SEEK_CUR)
                    elif elem_type == 8:
                        for _ in range(count):
                            (slen,) = struct.unpack("<Q", _read_exact(stream, 8))
                            stream.seek(slen, os.SEEK_CUR)
                    else:
                        for _ in range(count):
                            read_or_skip(elem_type, False)
                    return None
                if elem_type in _SCALAR_FORMATS and elem_type != 7:
                    fmt = _SCALAR_FORMATS[elem_type]
                    stride = struct.calcsize(fmt)
                    raw_arr = _read_exact(stream, count * stride)
                    return list(struct.unpack(f"<{count}{fmt[1:]}", raw_arr))
                return [read_or_skip(elem_type, True) for _ in range(count)]
            if vtype not in _SCALAR_FORMATS:
                raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
            fmt = _SCALAR_FORMATS[vtype]
            raw = _read_exact(stream, struct.calcsize(fmt))
            return struct.unpack(fmt, raw)[0] if keep else None

        fields: dict[str, LeanField] = {}
        for _ in range(n_kv):
            key = read_string()
            (vtype,) = struct.unpack("<I", _read_exact(stream, 4))
            keep = include_tokenizer or not key.startswith("tokenizer.")
            value = read_or_skip(vtype, keep)
            if keep:
                fields[key] = LeanField(value)

        alignment = (
            int(fields["general.alignment"].contents())
            if "general.alignment" in fields
            else 32
        )
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid GGUF alignment: {alignment}")

        raw_tensors: list[tuple[str, list[int], int, int]] = []
        for _ in range(n_tensors):
            name = read_string()
            (ndims,) = struct.unpack("<I", _read_exact(stream, 4))
            dims = list(struct.unpack(f"<{ndims}Q", _read_exact(stream, 8 * ndims)))
            qtype, rel_offset = struct.unpack("<IQ", _read_exact(stream, 12))
            raw_tensors.append((name, dims, qtype, rel_offset))

        header_end = stream.tell()
        data_base = ((header_end + alignment - 1) // alignment) * alignment
        tensors: list[LeanTensor] = []
        for name, dims, qtype, rel_offset in raw_tensors:
            tensor = LeanTensor(name, dims, qtype, data_base + rel_offset)
            if tensor.data_offset + tensor.n_bytes > file_size:
                raise ValueError(f"GGUF tensor exceeds file bounds: {name}")
            tensors.append(tensor)

    return LeanGGUFReader(fields, tensors)
