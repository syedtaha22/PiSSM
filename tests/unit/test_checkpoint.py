"""
Tests for checkpoint resolution.

Covers single-file and sharded local checkpoints, the unsafe-name and
path-confinement checks, SHA-256 pinning, and rejection of malformed
configs and indexes.
"""

import json

import pytest

from inference.checkpoint import CheckpointError, CheckpointSource, sha256_file


class TestLocalCheckpoints:
    """
    Resolving local directories.
    """

    def test_single_file_checkpoint(self, mamba_dir):
        """
        A directory with model.safetensors yields its tensor names.
        """
        src = CheckpointSource(str(mamba_dir))
        assert src.config["model_type"] == "mamba"
        assert "backbone.embeddings.weight" in src.weight_map
        assert set(src.weight_map.values()) == {"model.safetensors"}

    def test_tokenizer_path(self, mamba_dir):
        """
        tokenizer.json is found when present.
        """
        assert (
            CheckpointSource(str(mamba_dir)).tokenizer_path().name == "tokenizer.json"
        )

    def test_sharded_index_is_used(self, mamba_dir, tmp_path):
        """
        An index file's weight map is honoured.
        """
        (tmp_path / "config.json").write_text((mamba_dir / "config.json").read_text())
        index = {
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }
        }
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
        src = CheckpointSource(str(tmp_path))
        assert src.weight_map["b"] == "model-00002-of-00002.safetensors"

    def test_missing_weights(self, tmp_path):
        """
        A directory with a config but no weights is an error.
        """
        (tmp_path / "config.json").write_text("{}")
        with pytest.raises(CheckpointError, match="no model.safetensors"):
            CheckpointSource(str(tmp_path))

    def test_missing_config(self, tmp_path):
        """
        A directory without config.json is an error.
        """
        with pytest.raises(CheckpointError, match="config.json"):
            CheckpointSource(str(tmp_path))

    def test_config_must_be_an_object(self, tmp_path):
        """
        A config that is not a JSON object is rejected.
        """
        (tmp_path / "config.json").write_text("[1]")
        with pytest.raises(CheckpointError, match="not a JSON object"):
            CheckpointSource(str(tmp_path))


class TestSafety:
    """
    Name, path and digest checks.
    """

    @pytest.mark.parametrize(
        "name",
        [
            "../evil.safetensors",
            "/etc/passwd.safetensors",
            "a/b.safetensors",
            "x.bin",
            ".hidden.safetensors",
        ],
    )
    def test_unsafe_index_names_are_rejected(self, mamba_dir, tmp_path, name):
        """
        Index entries that are not plain weight file names are refused.

        Parameters
        ----------
        name : str
            A hostile file name.
        """
        (tmp_path / "config.json").write_text((mamba_dir / "config.json").read_text())
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"t": name}})
        )
        with pytest.raises(CheckpointError, match="unsafe"):
            CheckpointSource(str(tmp_path))

    def test_path_outside_allowed_roots(self, mamba_dir, tmp_path, monkeypatch):
        """
        With roots configured, a directory outside them is refused.
        """
        monkeypatch.setenv("PISSM_MODEL_ROOTS", str(tmp_path))
        with pytest.raises(CheckpointError, match="outside the allowed"):
            CheckpointSource(str(mamba_dir))

    def test_path_inside_allowed_roots(self, mamba_dir, monkeypatch):
        """
        A directory under a configured root is accepted.
        """
        monkeypatch.setenv("PISSM_MODEL_ROOTS", str(mamba_dir.parent))
        assert CheckpointSource(str(mamba_dir)).config

    def test_invalid_reference(self):
        """
        A string that is neither a directory nor a repo id is refused.
        """
        with pytest.raises(CheckpointError, match="neither"):
            CheckpointSource("not a path and not a repo")

    def test_downloads_can_be_disabled(self):
        """
        Repo ids are refused when downloads are off.
        """
        with pytest.raises(CheckpointError, match="downloads are disabled"):
            CheckpointSource("org/model", allow_download=False)

    def test_matching_digest_is_accepted(self, mamba_dir):
        """
        A pinned digest that matches lets the file through.
        """
        digest = sha256_file(mamba_dir / "model.safetensors")
        src = CheckpointSource(str(mamba_dir), sha256={"model.safetensors": digest})
        assert src.path_for("model.safetensors").exists()

    def test_wrong_digest_is_rejected(self, mamba_dir):
        """
        A pinned digest that does not match blocks the file.
        """
        src = CheckpointSource(str(mamba_dir), sha256={"model.safetensors": "0" * 64})
        with pytest.raises(CheckpointError, match="does not match"):
            src.path_for("model.safetensors")

    def test_path_for_rejects_traversal(self, mamba_dir):
        """
        path_for refuses names with directory components.
        """
        with pytest.raises(CheckpointError, match="unsafe"):
            CheckpointSource(str(mamba_dir)).path_for("../x.safetensors")


class TestVerificationMemo:
    """
    Pinned digests are not recomputed for files that have not changed.
    """

    def hashing_counter(self, monkeypatch):
        """
        Count calls to the digest function.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            Pytest's patching helper.

        Returns
        -------
        list
            A list that grows by one per hashed file.
        """
        import inference.checkpoint as module

        calls = []
        real = module.sha256_file

        def counting(path, *args, **kwargs):
            calls.append(path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(module, "sha256_file", counting)
        return calls

    def test_unchanged_file_is_hashed_once(self, mamba_dir, tmp_path, monkeypatch):
        """
        A second source with the same memo trusts the earlier verification.
        """
        calls = self.hashing_counter(monkeypatch)
        digest = sha256_file(mamba_dir / "model.safetensors")
        memo = tmp_path / "verified.json"
        pins = {"model.safetensors": digest}

        CheckpointSource(str(mamba_dir), pins, verify_memo=memo).path_for(
            "model.safetensors"
        )
        calls.clear()
        CheckpointSource(str(mamba_dir), pins, verify_memo=memo).path_for(
            "model.safetensors"
        )

        assert calls == [] and memo.exists()

    def test_changed_file_is_hashed_again(self, mamba_dir, tmp_path, monkeypatch):
        """
        Modifying a file invalidates its memo entry and a bad digest is caught.
        """
        copy = tmp_path / "copy"
        copy.mkdir()
        for name in ("config.json", "model.safetensors"):
            (copy / name).write_bytes((mamba_dir / name).read_bytes())
        digest = sha256_file(copy / "model.safetensors")
        memo = tmp_path / "verified.json"
        pins = {"model.safetensors": digest}
        CheckpointSource(str(copy), pins, verify_memo=memo).path_for(
            "model.safetensors"
        )
        calls = self.hashing_counter(monkeypatch)
        with open(copy / "model.safetensors", "ab") as f:
            f.write(b"\0")

        with pytest.raises(CheckpointError, match="does not match"):
            CheckpointSource(str(copy), pins, verify_memo=memo).path_for(
                "model.safetensors"
            )

        assert len(calls) == 1

    def test_corrupt_memo_is_ignored(self, mamba_dir, tmp_path):
        """
        An unreadable memo file does not prevent verification.
        """
        memo = tmp_path / "verified.json"
        memo.write_text("{not json")
        digest = sha256_file(mamba_dir / "model.safetensors")

        source = CheckpointSource(
            str(mamba_dir), {"model.safetensors": digest}, verify_memo=memo
        )

        assert source.path_for("model.safetensors").exists()
