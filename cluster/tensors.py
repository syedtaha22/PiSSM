"""
Wire encoding of tensors with integrity and size checks.

Activations travel as raw little-endian bytes with a dtype, shape and
CRC-32. The decoder validates every field before touching the bytes, so
a malformed or truncated message raises WireError instead of reaching
the engine.
"""

import zlib

import numpy as np

from proto.generated import inference_pb2 as pb

WIRE_F32 = pb.DTYPE_F32
WIRE_F16 = pb.DTYPE_F16
WIRE_I32 = pb.DTYPE_I32

_NP = {
    pb.DTYPE_F32: np.dtype("<f4"),
    pb.DTYPE_F16: np.dtype("<f2"),
    pb.DTYPE_I32: np.dtype("<i4"),
}

WIRE_DTYPE_NAMES = {"f32": WIRE_F32, "f16": WIRE_F16}


class WireError(ValueError):
    """
    Raised when a transported tensor is malformed or fails its checksum.
    """


def encode(array: np.ndarray, dtype: int) -> "pb.Tensor":
    """
    Encode an array as a Tensor message.

    Parameters
    ----------
    array : numpy.ndarray
        Data to send. Converted to the requested wire dtype.
    dtype : int
        One of WIRE_F32, WIRE_F16 or WIRE_I32.

    Returns
    -------
    pissm.Tensor
        The message, with its CRC-32 set.
    """
    data = np.ascontiguousarray(array, dtype=_NP[dtype]).tobytes()
    return pb.Tensor(
        dtype=dtype,
        shape=list(array.shape),
        data=data,
        crc32=zlib.crc32(data) & 0xFFFFFFFF,
    )


def decode(
    msg: "pb.Tensor", max_elements: int, expect_dtype: int | None = None
) -> np.ndarray:
    """
    Decode and validate a Tensor message.

    Parameters
    ----------
    msg : pissm.Tensor
        The received message.
    max_elements : int
        Largest element count accepted.
    expect_dtype : int or None
        If set, the only wire dtype accepted.

    Returns
    -------
    numpy.ndarray
        int32 for I32 tensors, float32 otherwise.

    Raises
    ------
    WireError
        If the dtype is unknown or unexpected, a dimension is negative,
        the element count exceeds max_elements, the byte length does not
        match, or the checksum fails.
    """
    if msg.dtype not in _NP:
        raise WireError(f"unknown tensor dtype {msg.dtype}")
    if expect_dtype is not None and msg.dtype != expect_dtype:
        raise WireError(f"expected dtype {expect_dtype}, got {msg.dtype}")
    shape = tuple(msg.shape)
    if len(shape) > 4 or any(s < 0 for s in shape):
        raise WireError(f"invalid tensor shape {shape}")
    count = 1
    for s in shape:
        count *= s
        if count > max_elements:
            raise WireError(f"tensor has more than {max_elements} elements")
    np_dtype = _NP[msg.dtype]
    if len(msg.data) != count * np_dtype.itemsize:
        raise WireError(
            f"tensor data is {len(msg.data)} bytes, expected {count * np_dtype.itemsize}"
        )
    if zlib.crc32(msg.data) & 0xFFFFFFFF != msg.crc32:
        raise WireError("tensor checksum mismatch")
    arr = np.frombuffer(msg.data, dtype=np_dtype).reshape(shape)
    if msg.dtype == pb.DTYPE_I32:
        return arr.astype(np.int32, copy=False)
    return arr.astype(np.float32)
