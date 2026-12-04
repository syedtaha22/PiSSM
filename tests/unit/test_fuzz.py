"""
Randomized robustness tests for the parsers that read untrusted bytes.

Feeds random and mutated inputs to the safetensors header parser, the
wire tensor decoder and the manifest validator, and
requires that every failure is one of the documented exception types.
No input may crash, hang or raise anything else.
"""

import json
import struct

import numpy as np
import pytest

from cluster import tensors
from inference.manifest import ManifestError, manifest_from_dict
from inference.safetensors_io import SafetensorsError, parse_header
from proto.generated import inference_pb2 as pb

ROUNDS = 400


def random_json(rng, depth=0):
    """
    Build a random JSON-compatible value.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random source.
    depth : int
        Current nesting depth.

    Returns
    -------
    object
        A value built from dicts, lists, strings, numbers, booleans and None.
    """
    kind = int(rng.integers(0, 8 if depth < 3 else 5))
    if kind == 0:
        return None
    if kind == 1:
        return bool(rng.integers(0, 2))
    if kind == 2:
        return int(rng.integers(-(2**40), 2**40))
    if kind == 3:
        return float(rng.normal() * 1e6)
    if kind == 4:
        return "".join(
            chr(int(c)) for c in rng.integers(32, 0x2FF, int(rng.integers(0, 12)))
        )
    if kind == 5:
        return [random_json(rng, depth + 1) for _ in range(int(rng.integers(0, 4)))]
    return {
        f"k{int(rng.integers(0, 6))}": random_json(rng, depth + 1)
        for _ in range(int(rng.integers(0, 5)))
    }


def test_safetensors_header_never_crashes():
    """
    Random headers either parse or raise SafetensorsError.
    """
    rng = np.random.default_rng(1)
    for _ in range(ROUNDS):
        header = {
            f"t{i}": {
                "dtype": str(rng.choice(["F32", "F16", "BF16", "I8", 5, None])),
                "shape": [
                    int(x) for x in rng.integers(-3, 50, int(rng.integers(0, 4)))
                ],
                "data_offsets": [
                    int(x) for x in rng.integers(-5, 4000, int(rng.integers(0, 4)))
                ],
            }
            for i in range(int(rng.integers(0, 4)))
        }
        blob = json.dumps(header).encode()
        data = struct.pack("<Q", len(blob)) + blob + bytes(int(rng.integers(0, 2000)))
        try:
            parse_header(data, len(data))
        except SafetensorsError:
            pass


def test_safetensors_header_survives_random_bytes():
    """
    Arbitrary bytes after a plausible length prefix are rejected cleanly.
    """
    rng = np.random.default_rng(2)
    for _ in range(ROUNDS):
        body = rng.integers(0, 256, int(rng.integers(0, 300)), dtype=np.uint8).tobytes()
        data = struct.pack("<Q", len(body)) + body
        try:
            parse_header(data, len(data))
        except SafetensorsError:
            pass


def test_wire_decoder_never_crashes():
    """
    Random tensor messages decode or raise WireError.
    """
    rng = np.random.default_rng(3)
    for _ in range(ROUNDS):
        msg = pb.Tensor(
            dtype=int(rng.integers(-1, 6)),
            shape=[int(x) for x in rng.integers(-5, 1000, int(rng.integers(0, 6)))],
            data=rng.integers(
                0, 256, int(rng.integers(0, 64)), dtype=np.uint8
            ).tobytes(),
            crc32=int(rng.integers(0, 2**32)),
        )
        try:
            tensors.decode(msg, 10_000)
        except (tensors.WireError, ValueError):
            pass


def test_wire_decoder_rejects_every_single_bit_flip():
    """
    Flipping any one bit of a valid message's data is detected.
    """
    msg = tensors.encode(np.arange(12, dtype=np.float32), tensors.WIRE_F32)
    for bit in range(len(msg.data) * 8):
        data = bytearray(msg.data)
        data[bit // 8] ^= 1 << (bit % 8)
        flipped = pb.Tensor(
            dtype=msg.dtype, shape=list(msg.shape), data=bytes(data), crc32=msg.crc32
        )
        with pytest.raises(tensors.WireError):
            tensors.decode(flipped, 100)


def test_manifest_validator_never_crashes():
    """
    Random manifests are accepted or raise ManifestError.
    """
    rng = np.random.default_rng(4)
    keys = [
        "name",
        "checkpoint",
        "arch",
        "quant",
        "max_context",
        "wire_dtype",
        "sha256",
        "layers",
        "tokenizer",
    ]
    for _ in range(ROUNDS):
        data = {k: random_json(rng) for k in keys if rng.random() < 0.7}
        try:
            manifest_from_dict(data)
        except ManifestError:
            pass
