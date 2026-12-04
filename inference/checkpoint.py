"""
Checkpoint resolution and integrity checks.

A checkpoint reference is either a local directory or a Hugging Face
repo id. The orchestrator reads only config.json and the tensor index;
each worker resolves just the weight files its shard needs. File names
that come from an index are validated as plain basenames, local
directories can be confined to allowed roots, and weight files can be
pinned to SHA-256 digests.
"""

import hashlib
import json
import os
import re
from pathlib import Path

from inference.safetensors_io import SafetensorsError, read_header

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
_WEIGHT_FILE_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,200}\.safetensors$")
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024


class CheckpointError(RuntimeError):
    """
    Raised when a checkpoint cannot be resolved, is malformed, or fails
    an integrity or access check.
    """


def allowed_roots() -> list:
    """
    Local directories checkpoints may be read from.

    Returns
    -------
    list[pathlib.Path]
        Resolved paths from PISSM_MODEL_ROOTS (colon separated). Empty
        means local checkpoints are not confined.
    """
    raw = os.environ.get("PISSM_MODEL_ROOTS", "")
    return [Path(p).resolve() for p in raw.split(os.pathsep) if p]


def _read_json(path: Path, limit: int) -> dict:
    """
    Read a size-limited JSON file.

    Parameters
    ----------
    path : pathlib.Path
        File to read.
    limit : int
        Maximum accepted size in bytes.

    Returns
    -------
    dict
        The parsed object.

    Raises
    ------
    CheckpointError
        If the file is too large, unreadable, or not a JSON object.
    """
    try:
        if path.stat().st_size > limit:
            raise CheckpointError(f"{path.name} is larger than {limit} bytes")
        data = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise CheckpointError(f"cannot read {path.name}: {err}") from err
    if not isinstance(data, dict):
        raise CheckpointError(f"{path.name} is not a JSON object")
    return data


def sha256_file(path, chunk: int = 1 << 22) -> str:
    """
    SHA-256 digest of a file.

    Parameters
    ----------
    path : str or os.PathLike
        File to hash.
    chunk : int
        Read size in bytes.

    Returns
    -------
    str
        Lowercase hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class CheckpointSource:
    """
    A resolved checkpoint: its config, tensor index and weight files.

    Parameters
    ----------
    ref : str
        Local directory or Hugging Face repo id.
    sha256 : dict[str, str] or None
        Expected SHA-256 digests by weight file name. Files listed here
        are verified before they are used.
    allow_download : bool
        If False, repo ids are rejected, for air-gapped nodes.
    verify_memo : pathlib.Path or None
        File that remembers which files already matched their pinned
        digest, keyed by path, size and modification time, so an
        unchanged file is not hashed again on every load.

    Raises
    ------
    CheckpointError
        If the reference is invalid, outside the allowed roots, or its
        metadata is missing or malformed.
    """

    def __init__(
        self,
        ref: str,
        sha256: dict | None = None,
        allow_download: bool = True,
        verify_memo: Path | None = None,
    ) -> None:
        self.ref = ref
        self.sha256 = {k: v.lower() for k, v in (sha256 or {}).items()}
        self._verified: set = set()
        self._memo_path = verify_memo
        self._memo: set | None = None
        self._local: Path | None = None
        self._repo: str | None = None

        if os.path.isdir(ref):
            root = Path(ref).resolve()
            roots = allowed_roots()
            if roots and not any(root == r or r in root.parents for r in roots):
                raise CheckpointError(
                    f"checkpoint path '{ref}' is outside the allowed model roots"
                )
            self._local = root
        elif _REPO_ID_RE.match(ref):
            if not allow_download:
                raise CheckpointError(
                    f"'{ref}' is a repo id but downloads are disabled"
                )
            self._repo = ref
        else:
            raise CheckpointError(f"'{ref}' is neither a directory nor a valid repo id")

        self.config = self._load_config()
        self.weight_map = self._load_weight_map()

    # --- metadata ------------------------------------------------------

    def _hub_file(self, filename: str) -> Path:
        """
        Download one file from the repo through the local cache.

        Parameters
        ----------
        filename : str
            File name within the repo.

        Returns
        -------
        pathlib.Path
            Local path of the cached file.

        Raises
        ------
        CheckpointError
            If the file cannot be fetched.
        """
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as err:
            raise CheckpointError(
                "huggingface_hub is needed to fetch repo ids"
            ) from err
        try:
            return Path(hf_hub_download(repo_id=self._repo, filename=filename))
        except Exception as err:
            raise CheckpointError(
                f"cannot fetch {filename} from {self._repo}: {err}"
            ) from err

    def _load_config(self) -> dict:
        """
        Read config.json.

        Returns
        -------
        dict
            The model config.
        """
        path = (
            self._local / "config.json"
            if self._local
            else self._hub_file("config.json")
        )
        return _read_json(path, MAX_CONFIG_BYTES)

    def _load_weight_map(self) -> dict:
        """
        Build the tensor name to file name map.

        Returns
        -------
        dict[str, str]
            Tensor name to weight file name.

        Raises
        ------
        CheckpointError
            If no weights are found or an index entry names an unsafe file.
        """
        index = None
        if self._local:
            idx = self._local / "model.safetensors.index.json"
            if idx.exists():
                index = _read_json(idx, MAX_INDEX_BYTES)
        else:
            try:
                index = _read_json(
                    self._hub_file("model.safetensors.index.json"), MAX_INDEX_BYTES
                )
            except CheckpointError:
                index = None

        if index is not None:
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise CheckpointError("index has no weight_map")
        else:
            single = "model.safetensors"
            if self._local:
                path = self._local / single
                if not path.exists():
                    raise CheckpointError(f"no {single} or index found in '{self.ref}'")
                try:
                    names = read_header(path).keys()
                except SafetensorsError as err:
                    raise CheckpointError(f"{single}: {err}") from err
            else:
                names = self._remote_names()
            weight_map = {name: single for name in names}

        for filename in set(weight_map.values()):
            if not isinstance(filename, str) or not _WEIGHT_FILE_RE.match(filename):
                raise CheckpointError(f"unsafe weight file name in index: {filename!r}")
        return dict(weight_map)

    def _remote_names(self) -> list:
        """
        Tensor names of a single-file repo checkpoint, without downloading it.

        Returns
        -------
        list[str]
            Tensor names from the remote safetensors header.
        """
        try:
            from huggingface_hub import get_safetensors_metadata

            meta = get_safetensors_metadata(self._repo)
        except Exception as err:
            raise CheckpointError(
                f"cannot read safetensors metadata of {self._repo}: {err}"
            ) from err
        return list(meta.weight_map.keys())

    # --- files ---------------------------------------------------------

    def path_for(self, filename: str) -> Path:
        """
        Resolve a weight file to a local path, verifying its digest.

        Parameters
        ----------
        filename : str
            Weight file name from the tensor index.

        Returns
        -------
        pathlib.Path
            Local path of the verified file.

        Raises
        ------
        CheckpointError
            If the name is unsafe, the file is missing, or its digest
            does not match the pinned value.
        """
        if not _WEIGHT_FILE_RE.match(filename):
            raise CheckpointError(f"unsafe weight file name: {filename!r}")
        path = self._local / filename if self._local else self._hub_file(filename)
        if not path.exists():
            raise CheckpointError(f"weight file {filename} not found")
        expected = self.sha256.get(filename)
        if expected and filename not in self._verified:
            memo_key = self._memo_key(path, expected)
            if memo_key is None or memo_key not in self._load_memo():
                actual = sha256_file(path)
                if actual != expected:
                    raise CheckpointError(
                        f"{filename} digest {actual[:12]}... does not match pinned "
                        f"{expected[:12]}..."
                    )
                self._remember(memo_key)
            self._verified.add(filename)
        return path

    def _memo_key(self, path: Path, expected: str) -> str | None:
        """
        Key identifying one verified state of a file.

        Parameters
        ----------
        path : pathlib.Path
            The weight file.
        expected : str
            The pinned digest.

        Returns
        -------
        str or None
            A key, or None if the file cannot be examined.
        """
        try:
            st = path.stat()
        except OSError:
            return None
        return f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{expected}"

    def _load_memo(self) -> set:
        """
        Read the verification memo once.

        Returns
        -------
        set[str]
            Keys of files verified earlier.
        """
        if self._memo is None:
            self._memo = set()
            if self._memo_path is not None:
                try:
                    self._memo = set(json.loads(self._memo_path.read_text()))
                except (OSError, ValueError, TypeError):
                    self._memo = set()
        return self._memo

    def _remember(self, key: str | None) -> None:
        """
        Record that a file matched its digest.

        Parameters
        ----------
        key : str or None
            The memo key, or None to skip recording.
        """
        if key is None or self._memo_path is None:
            return
        memo = self._load_memo()
        memo.add(key)
        try:
            self._memo_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = self._memo_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(sorted(memo)[-512:]))
            os.replace(tmp, self._memo_path)
        except OSError:
            pass

    def signature(self, filename: str) -> tuple | None:
        """
        Size and modification time of a weight file that is already local.

        Parameters
        ----------
        filename : str
            Weight file name from the tensor index.

        Returns
        -------
        tuple[int, int] or None
            (size, modification time in nanoseconds), or None if the file
            is not present locally. Nothing is downloaded.
        """
        if not _WEIGHT_FILE_RE.match(filename):
            return None
        try:
            if self._local:
                path = self._local / filename
            else:
                from huggingface_hub import hf_hub_download

                path = Path(
                    hf_hub_download(
                        repo_id=self._repo, filename=filename, local_files_only=True
                    )
                )
            st = path.stat()
        except Exception:  # noqa: BLE001
            return None
        return (st.st_size, st.st_mtime_ns)

    def optional_file(self, name: str) -> Path | None:
        """
        Path of an auxiliary file if the checkpoint ships one.

        Parameters
        ----------
        name : str
            File name within the checkpoint, such as "tokenizer.json".

        Returns
        -------
        pathlib.Path or None
            The file, or None if absent.
        """
        if self._local:
            path = self._local / name
            return path if path.is_file() else None
        try:
            return self._hub_file(name)
        except CheckpointError:
            return None

    def tokenizer_path(self) -> Path | None:
        """
        Path of tokenizer.json if the checkpoint ships one.

        Returns
        -------
        pathlib.Path or None
            The tokenizer file, or None if absent.
        """
        return self.optional_file("tokenizer.json")
