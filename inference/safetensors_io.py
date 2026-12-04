"""
Bounds-checked, memory-mapped safetensors reader.

Only the header is parsed up front. Tensor bytes stay in the page cache
and are exposed as zero-copy numpy views, so loading a shard never holds
a second copy of the checkpoint in anonymous memory. Every offset taken
from the header is validated against the file size before use, so a
corrupt or hostile file raises an error instead of reading out of range.
"""

import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_HEADER_BYTES = 64 * 1024 * 1024

_DTYPES = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
}


class SafetensorsError(ValueError):
    """
    Raised when a safetensors file is malformed or unsupported.
    """


@dataclass(frozen=True)
class TensorInfo:
    """
    Header entry for one tensor.

    Parameters
    ----------
    name : str
        Tensor name.
    dtype : str
        Safetensors dtype code: "F32", "F16" or "BF16".
    shape : tuple[int, ...]
        Tensor shape.
    start : int
        Byte offset of the tensor's data within the file.
    end : int
        Byte offset one past the tensor's last byte.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def numel(self) -> int:
        """
        Number of elements in the tensor.

        Returns
        -------
        int
            Product of the shape.
        """
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def nbytes(self) -> int:
        """
        Size of the tensor's data in bytes.

        Returns
        -------
        int
            Byte length of the tensor's data region.
        """
        return self.end - self.start


def parse_header(buf, file_size: int) -> tuple[dict[str, TensorInfo], int]:
    """
    Parse and validate a safetensors header.

    Parameters
    ----------
    buf : bytes-like
        The start of the file, at least the 8 length bytes and header.
    file_size : int
        Total size of the file in bytes.

    Returns
    -------
    tuple[dict[str, TensorInfo], int]
        Tensor name to info, and the byte offset where data begins.

    Raises
    ------
    SafetensorsError
        If the header is oversized, truncated, not valid JSON, or any
        entry has an unsupported dtype, inconsistent size, or offsets
        outside the file.
    """
    if file_size < 8:
        raise SafetensorsError("file too small to hold a header")
    (header_len,) = struct.unpack("<Q", bytes(buf[:8]))
    if header_len > MAX_HEADER_BYTES or 8 + header_len > file_size:
        raise SafetensorsError(f"invalid header length {header_len}")
    try:
        raw = json.loads(bytes(buf[8 : 8 + header_len]))
    except (ValueError, UnicodeDecodeError) as err:
        raise SafetensorsError(f"header is not valid JSON: {err}") from err
    if not isinstance(raw, dict):
        raise SafetensorsError("header is not a JSON object")

    data_start = 8 + header_len
    data_size = file_size - data_start
    tensors: dict[str, TensorInfo] = {}
    for name, entry in raw.items():
        if name == "__metadata__":
            continue
        try:
            dtype = entry["dtype"]
            shape = tuple(int(s) for s in entry["shape"])
            begin, end = (int(v) for v in entry["data_offsets"])
        except (KeyError, TypeError, ValueError) as err:
            raise SafetensorsError(f"malformed entry for tensor '{name}'") from err
        if dtype not in _DTYPES:
            raise SafetensorsError(f"tensor '{name}' has unsupported dtype {dtype}")
        if any(s < 0 for s in shape):
            raise SafetensorsError(f"tensor '{name}' has a negative dimension")
        if not 0 <= begin <= end <= data_size:
            raise SafetensorsError(f"tensor '{name}' has offsets outside the file")
        info = TensorInfo(name, dtype, shape, data_start + begin, data_start + end)
        if info.nbytes != info.numel * _DTYPES[dtype][1]:
            raise SafetensorsError(f"tensor '{name}' size does not match its shape")
        tensors[name] = info
    return tensors, data_start


class SafetensorsFile:
    """
    A memory-mapped safetensors file.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the file.

    Raises
    ------
    SafetensorsError
        If the header fails validation.
    FileNotFoundError
        If the file does not exist.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        try:
            size = os.fstat(self._fd).st_size
            if size < 8:
                raise SafetensorsError("file too small to hold a header")
            self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(self._fd)
            raise
        try:
            self.tensors, self.data_start = parse_header(self._mm, size)
        except BaseException:
            self.close()
            raise

    def tensor(self, name: str) -> tuple[np.ndarray, str]:
        """
        Zero-copy view of one tensor's stored bytes.

        Parameters
        ----------
        name : str
            Tensor name.

        Returns
        -------
        tuple[numpy.ndarray, str]
            A read-only array with the tensor's shape, and its dtype
            code. BF16 tensors are returned as raw uint16 bit patterns.

        Raises
        ------
        KeyError
            If the tensor is not in the file.
        """
        info = self.tensors[name]
        np_dtype, _ = _DTYPES[info.dtype]
        arr = np.frombuffer(
            self._mm, dtype=np_dtype, count=info.numel, offset=info.start
        ).reshape(info.shape)
        return arr, info.dtype

    def close(self) -> None:
        """
        Release the mapping and file descriptor.
        """
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass
            self._mm = None
        fd = getattr(self, "_fd", None)
        if fd is not None:
            os.close(fd)
            self._fd = None

    def __enter__(self) -> "SafetensorsFile":  # noqa: PYI034
        """
        Enter the context, returning the open file.
        """
        return self

    def __exit__(self, *exc) -> None:
        """
        Leave the context and close the file.
        """
        self.close()


def read_header(path) -> dict[str, TensorInfo]:
    """
    Read only a file's header, without mapping its data.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the safetensors file.

    Returns
    -------
    dict[str, TensorInfo]
        Tensor name to header entry.

    Raises
    ------
    SafetensorsError
        If the header fails validation.
    """
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        head = f.read(8)
        if len(head) < 8:
            raise SafetensorsError("file too small to hold a header")
        (header_len,) = struct.unpack("<Q", head)
        if header_len > MAX_HEADER_BYTES or 8 + header_len > size:
            raise SafetensorsError(f"invalid header length {header_len}")
        head += f.read(header_len)
    tensors, _ = parse_header(head, size)
    return tensors
