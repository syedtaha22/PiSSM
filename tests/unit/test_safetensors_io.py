"""
Tests for the bounds-checked safetensors reader.

Covers valid files and every way a header can be malformed or hostile:
oversized length, truncated data, offsets outside the file, bad dtype,
inconsistent sizes and invalid JSON.
"""

import json
import struct

import numpy as np
import pytest

from inference.safetensors_io import (
    SafetensorsError,
    SafetensorsFile,
    read_header,
)


def write_file(path, header, data=b""):
    """
    Write a safetensors-style file with an arbitrary header object.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    header : dict or bytes
        Header content, or raw header bytes.
    data : bytes
        Data section.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    blob = header if isinstance(header, bytes) else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)
    return path


def valid_header(shape=(2, 3), dtype="F32", start=0, end=24):
    """
    Build a one-tensor header.

    Parameters
    ----------
    shape : tuple[int, ...]
        Tensor shape.
    dtype : str
        Safetensors dtype code.
    start : int
        Data start offset.
    end : int
        Data end offset.

    Returns
    -------
    dict
        The header.
    """
    return {"w": {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}}


class TestValidFiles:
    """
    Reading well-formed files.
    """

    def test_reads_f32_tensor(self, tmp_path):
        """
        A tensor's values come back exactly as written.
        """
        values = np.arange(6, dtype=np.float32).reshape(2, 3)
        path = write_file(tmp_path / "a.safetensors", valid_header(), values.tobytes())
        with SafetensorsFile(path) as f:
            arr, dtype = f.tensor("w")
        assert dtype == "F32"
        assert np.array_equal(arr, values)

    def test_view_is_zero_copy_and_read_only(self, tmp_path):
        """
        The returned array maps the file and cannot be written.
        """
        values = np.ones(6, dtype=np.float32)
        path = write_file(
            tmp_path / "a.safetensors", valid_header((6,), end=24), values.tobytes()
        )
        with SafetensorsFile(path) as f:
            arr, _ = f.tensor("w")
            assert not arr.flags.writeable
            del arr

    def test_bf16_returns_raw_bits(self, tmp_path):
        """
        BF16 data is exposed as uint16 bit patterns.
        """
        bits = np.array([0x3F80, 0x4000], dtype=np.uint16)
        path = write_file(
            tmp_path / "a.safetensors", valid_header((2,), "BF16", 0, 4), bits.tobytes()
        )
        with SafetensorsFile(path) as f:
            arr, dtype = f.tensor("w")
            assert dtype == "BF16"
            assert arr.tolist() == [0x3F80, 0x4000]
            del arr

    def test_metadata_entry_is_ignored(self, tmp_path):
        """
        The __metadata__ key is not treated as a tensor.
        """
        header = {"__metadata__": {"format": "pt"}, **valid_header()}
        path = write_file(tmp_path / "a.safetensors", header, bytes(24))
        assert list(read_header(path)) == ["w"]


class TestMalformedFiles:
    """
    Files that must be rejected.
    """

    def test_header_longer_than_file(self, tmp_path):
        """
        A declared header length past the end of the file is rejected.
        """
        path = tmp_path / "a.safetensors"
        path.write_bytes(struct.pack("<Q", 10_000) + b"{}")
        with pytest.raises(SafetensorsError, match="header length"):
            read_header(path)

    def test_enormous_header_length(self, tmp_path):
        """
        A header length beyond the limit is rejected without reading it.
        """
        path = tmp_path / "a.safetensors"
        path.write_bytes(struct.pack("<Q", 2**62) + b"{}")
        with pytest.raises(SafetensorsError):
            read_header(path)

    def test_file_too_small(self, tmp_path):
        """
        A file shorter than the length prefix is rejected.
        """
        path = tmp_path / "a.safetensors"
        path.write_bytes(b"abc")
        with pytest.raises(SafetensorsError):
            SafetensorsFile(path)

    def test_invalid_json(self, tmp_path):
        """
        A header that is not JSON is rejected.
        """
        path = write_file(tmp_path / "a.safetensors", b"not json at all")
        with pytest.raises(SafetensorsError, match="JSON"):
            read_header(path)

    def test_offsets_outside_file(self, tmp_path):
        """
        Offsets beyond the data section are rejected.
        """
        path = write_file(tmp_path / "a.safetensors", valid_header(end=24), bytes(8))
        with pytest.raises(SafetensorsError, match="outside"):
            read_header(path)

    def test_reversed_offsets(self, tmp_path):
        """
        An end offset before the start offset is rejected.
        """
        path = write_file(
            tmp_path / "a.safetensors", valid_header(start=16, end=8), bytes(32)
        )
        with pytest.raises(SafetensorsError):
            read_header(path)

    def test_unsupported_dtype(self, tmp_path):
        """
        Dtypes the engine cannot use are rejected up front.
        """
        path = write_file(
            tmp_path / "a.safetensors", valid_header(dtype="I8", end=6), bytes(6)
        )
        with pytest.raises(SafetensorsError, match="unsupported dtype"):
            read_header(path)

    def test_size_does_not_match_shape(self, tmp_path):
        """
        A data region that disagrees with the shape is rejected.
        """
        path = write_file(
            tmp_path / "a.safetensors", valid_header((2, 3), end=20), bytes(32)
        )
        with pytest.raises(SafetensorsError, match="does not match"):
            read_header(path)

    def test_negative_dimension(self, tmp_path):
        """
        A negative dimension is rejected.
        """
        path = write_file(
            tmp_path / "a.safetensors", valid_header((-1, 3), end=0), bytes(8)
        )
        with pytest.raises(SafetensorsError):
            read_header(path)

    def test_header_not_an_object(self, tmp_path):
        """
        A JSON array header is rejected.
        """
        path = write_file(tmp_path / "a.safetensors", b"[1, 2]")
        with pytest.raises(SafetensorsError, match="object"):
            read_header(path)

    def test_missing_entry_fields(self, tmp_path):
        """
        An entry without dtype, shape or offsets is rejected.
        """
        path = write_file(tmp_path / "a.safetensors", {"w": {"dtype": "F32"}})
        with pytest.raises(SafetensorsError, match="malformed"):
            read_header(path)
