"""
On-disk cache of quantized weight matrices.

Quantizing a checkpoint reads every weight once and writes it back at a
quarter of the size. The cache keeps the quantized matrices of each layer
in a file of their own, so a later load maps those files read-only and
hands the engine pointers into the mapping. A reload then reads about a
quarter of the bytes, skips quantization, and holds the weights in the
page cache, where the kernel can drop and re-read them under memory
pressure instead of swapping them out.

Files are keyed by the source files' sizes and modification times, the
model config, the quantization and the engine version, so a changed
checkpoint or engine never reuses stale data. Every matrix carries a
CRC-32 that is checked before use, and a file that fails any check is
ignored and rewritten from the checkpoint.
"""

import hashlib
import json
import mmap
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"PISSMQ1\0"
FORMAT_VERSION = 1
ALIGN = 64
MAX_HEADER_BYTES = 1 << 20
ENV_CACHE = "PISSM_WEIGHT_CACHE"


@dataclass(frozen=True)
class CachedMatrix:
    """
    One matrix stored in a cache file.

    Parameters
    ----------
    fmt : int
        Engine storage format code.
    rows : int
        Row count.
    cols : int
        Column count.
    offset : int
        Byte offset of the data in the file.
    nbytes : int
        Byte length of the data.
    crc32 : int
        CRC-32 of the data.
    """

    fmt: int
    rows: int
    cols: int
    offset: int
    nbytes: int
    crc32: int


class OpenGroup:
    """
    A cache file mapped read-only.

    Parameters
    ----------
    mm : mmap.mmap
        The mapping.
    entries : dict
        (slot, layer) to CachedMatrix.
    """

    def __init__(self, mm: mmap.mmap, entries: dict) -> None:
        self.mm = mm
        self.entries = entries
        self.array = np.frombuffer(mm, dtype=np.uint8)

    def address(self, entry: CachedMatrix) -> int:
        """
        Address of a matrix's data inside the mapping.

        Parameters
        ----------
        entry : CachedMatrix
            The matrix.

        Returns
        -------
        int
            Memory address.
        """
        return self.array.ctypes.data + entry.offset

    def verify(self, entry: CachedMatrix) -> bool:
        """
        Check a matrix's CRC-32.

        Parameters
        ----------
        entry : CachedMatrix
            The matrix.

        Returns
        -------
        bool
            True if the stored data matches its checksum.
        """
        view = memoryview(self.mm)[entry.offset : entry.offset + entry.nbytes]
        try:
            return (zlib.crc32(view) & 0xFFFFFFFF) == entry.crc32
        finally:
            view.release()

    def close(self) -> None:
        """
        Release the mapping. The engine must no longer use its memory.
        """
        self.array = None
        try:
            self.mm.close()
        except BufferError:
            pass


def verify_memo_path() -> Path | None:
    """
    Location of the file that remembers verified weight digests.

    Returns
    -------
    pathlib.Path or None
        A file next to the weight cache, or None when the cache is
        disabled.
    """
    from inference import native

    cache = WeightCache.from_environment(native.cache_dir() / "weights")
    return None if cache is None else cache.root / "verified.json"


class WeightCache:
    """
    A directory of cached quantized weights.

    Parameters
    ----------
    root : pathlib.Path
        Cache directory, created with owner-only permissions.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def from_environment(cls, default_root: Path) -> "WeightCache | None":
        """
        Build the cache selected by PISSM_WEIGHT_CACHE.

        Parameters
        ----------
        default_root : pathlib.Path
            Directory used when the variable is unset.

        Returns
        -------
        WeightCache or None
            None if the variable is "off" or the directory cannot be created.
        """
        value = os.environ.get(ENV_CACHE, "")
        if value.lower() in ("off", "0", "false", "no"):
            return None
        root = Path(value) if value else default_root
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            return None
        return cls(root)

    @staticmethod
    def key(config: dict, quant: str, engine_id, files: dict) -> str:
        """
        Name the cache directory for one checkpoint and quantization.

        Parameters
        ----------
        config : dict
            The model's config.
        quant : str
            Weight storage format.
        engine_id : int or str
            Identity of the engine build, which changes whenever the quantizers might.
        files : dict
            Source file name to (size, modification time in nanoseconds).

        Returns
        -------
        str
            A hexadecimal key.
        """
        payload = {
            "version": FORMAT_VERSION,
            "engine": engine_id,
            "quant": quant,
            "config": hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()
            ).hexdigest(),
            "files": {k: list(v) for k, v in sorted(files.items())},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
            :32
        ]

    def path(self, key: str, group: str) -> Path:
        """
        File holding one group of matrices.

        Parameters
        ----------
        key : str
            Cache key.
        group : str
            Group name, such as "layer-0003" or "embed".

        Returns
        -------
        pathlib.Path
            The file path.
        """
        return self.root / key / f"{group}.q"

    def open(self, key: str, group: str) -> OpenGroup | None:
        """
        Map a cache file and validate its structure.

        Parameters
        ----------
        key : str
            Cache key.
        group : str
            Group name.

        Returns
        -------
        OpenGroup or None
            The mapped group, or None if the file is missing or malformed.
        """
        path = self.path(key, group)
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return None
        try:
            size = os.fstat(fd).st_size
            if size < 16:
                return None
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)
        entries = self._parse(mm, size)
        if entries is None:
            mm.close()
            return None
        return OpenGroup(mm, entries)

    @staticmethod
    def _parse(mm: mmap.mmap, size: int) -> dict | None:
        """
        Validate a mapped file's header and entries.

        Parameters
        ----------
        mm : mmap.mmap
            The mapping.
        size : int
            File size.

        Returns
        -------
        dict or None
            (slot, layer) to CachedMatrix, or None if anything is invalid.
        """
        if mm[:8] != MAGIC:
            return None
        (header_len,) = struct.unpack("<Q", mm[8:16])
        if header_len > MAX_HEADER_BYTES or 16 + header_len > size:
            return None
        try:
            header = json.loads(bytes(mm[16 : 16 + header_len]))
            if header.get("version") != FORMAT_VERSION:
                return None
            entries = {}
            for item in header["entries"]:
                entry = CachedMatrix(
                    int(item["fmt"]),
                    int(item["rows"]),
                    int(item["cols"]),
                    int(item["offset"]),
                    int(item["nbytes"]),
                    int(item["crc32"]),
                )
                if entry.offset < 16 + header_len or entry.nbytes <= 0:
                    return None
                if entry.offset + entry.nbytes > size:
                    return None
                entries[(str(item["slot"]), int(item["layer"]))] = entry
        except (ValueError, KeyError, TypeError):
            return None
        return entries

    def write(self, key: str, group: str, matrices: list) -> bool:
        """
        Write a cache file atomically.

        Parameters
        ----------
        key : str
            Cache key.
        group : str
            Group name.
        matrices : list[tuple]
            Items of (slot, layer, fmt, rows, cols, memoryview of the data).

        Returns
        -------
        bool
            True if the file was written, False if the cache directory is
            not writable.
        """
        path = self.path(key, group)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            crcs = [zlib.crc32(data) & 0xFFFFFFFF for *_, data in matrices]
            start = 4096
            while True:
                entries = []
                offset = start
                for (slot, layer, fmt, rows, cols, data), crc in zip(matrices, crcs):
                    entries.append(
                        {
                            "slot": slot,
                            "layer": layer,
                            "fmt": fmt,
                            "rows": rows,
                            "cols": cols,
                            "offset": offset,
                            "nbytes": len(data),
                            "crc32": crc,
                        }
                    )
                    offset = (offset + len(data) + ALIGN - 1) // ALIGN * ALIGN
                header = json.dumps(
                    {"version": FORMAT_VERSION, "entries": entries}
                ).encode()
                if 16 + len(header) <= start:
                    break
                start += 4096
            with open(tmp, "wb") as f:
                f.write(MAGIC + struct.pack("<Q", len(header)) + header)
                for item, (_, _, _, _, _, data) in zip(entries, matrices):
                    f.seek(item["offset"])
                    f.write(data)
                f.truncate(offset)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
            return True
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass
            return False
