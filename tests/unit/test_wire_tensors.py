"""
Tests for the wire encoding of tensors.

Covers round trips for each wire dtype and every validation failure the
decoder must catch before bytes reach the engine.
"""

import numpy as np
import pytest

from cluster import tensors
from proto.generated import inference_pb2 as pb


class TestRoundTrip:
    """
    Encoding followed by decoding.
    """

    def test_f32_exact(self):
        """
        float32 data survives a round trip exactly.
        """
        x = np.random.default_rng(0).normal(size=(3, 5)).astype(np.float32)
        out = tensors.decode(tensors.encode(x, tensors.WIRE_F32), 100)
        assert out.dtype == np.float32
        assert np.array_equal(out, x)

    def test_f16_is_close(self):
        """
        float16 transport is accurate to half precision.
        """
        x = np.random.default_rng(1).normal(size=(4, 8)).astype(np.float32)
        out = tensors.decode(tensors.encode(x, tensors.WIRE_F16), 100)
        assert np.allclose(out, x, rtol=2e-3, atol=1e-3)

    def test_f16_halves_the_payload(self):
        """
        f16 data is half the size of f32 data.
        """
        x = np.zeros((16, 16), dtype=np.float32)
        assert len(tensors.encode(x, tensors.WIRE_F16).data) * 2 == len(
            tensors.encode(x, tensors.WIRE_F32).data
        )

    def test_int32_tokens(self):
        """
        Token ids decode as int32.
        """
        x = np.array([1, 2, 3, 50000], dtype=np.int32)
        out = tensors.decode(tensors.encode(x, tensors.WIRE_I32), 10)
        assert out.dtype == np.int32
        assert out.tolist() == [1, 2, 3, 50000]


class TestValidation:
    """
    Inputs the decoder must reject.
    """

    def test_corrupted_byte_fails_checksum(self):
        """
        Flipping one data bit is detected.
        """
        msg = tensors.encode(np.ones(8, dtype=np.float32), tensors.WIRE_F32)
        data = bytearray(msg.data)
        data[3] ^= 0x01
        msg.data = bytes(data)
        with pytest.raises(tensors.WireError, match="checksum"):
            tensors.decode(msg, 100)

    def test_truncated_data(self):
        """
        Data shorter than the shape requires is rejected.
        """
        msg = tensors.encode(np.ones(8, dtype=np.float32), tensors.WIRE_F32)
        msg.data = msg.data[:-4]
        with pytest.raises(tensors.WireError, match="bytes"):
            tensors.decode(msg, 100)

    def test_too_many_elements(self):
        """
        A tensor beyond the element limit is rejected before allocation.
        """
        msg = pb.Tensor(dtype=pb.DTYPE_F32, shape=[10**9, 10**9])
        with pytest.raises(tensors.WireError, match="more than"):
            tensors.decode(msg, 1000)

    def test_negative_dimension(self):
        """
        A negative dimension is rejected.
        """
        msg = pb.Tensor(dtype=pb.DTYPE_F32, shape=[-2, 3])
        with pytest.raises(tensors.WireError, match="shape"):
            tensors.decode(msg, 1000)

    def test_too_many_dimensions(self):
        """
        More than four dimensions are rejected.
        """
        msg = pb.Tensor(dtype=pb.DTYPE_F32, shape=[1, 1, 1, 1, 1])
        with pytest.raises(tensors.WireError, match="shape"):
            tensors.decode(msg, 1000)

    def test_unknown_dtype(self):
        """
        An unknown dtype value is rejected.
        """
        msg = pb.Tensor(dtype=7, shape=[1])
        with pytest.raises(tensors.WireError, match="dtype"):
            tensors.decode(msg, 10)

    def test_unexpected_dtype(self):
        """
        A dtype other than the expected one is rejected.
        """
        msg = tensors.encode(np.ones(2, dtype=np.float32), tensors.WIRE_F32)
        with pytest.raises(tensors.WireError, match="expected dtype"):
            tensors.decode(msg, 10, expect_dtype=tensors.WIRE_I32)
