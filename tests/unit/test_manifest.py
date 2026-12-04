"""
Tests for model manifest parsing and validation.

Covers FR-MR-01 (manifest storage), FR-MR-03 (validation with
clear error messages). Uses temporary YAML files via pytest's
tmp_path fixture.
"""

import pytest
import yaml

from inference.manifest import ManifestError, load_manifest, manifest_from_dict

VALID_MANIFEST_DATA = {
    "name": "mamba-130m",
    "arch": "mamba",
    "checkpoint": "state-spaces/mamba-130m-hf",
    "layers": 24,
    "hidden_dim": 768,
    "state_dim": 16,
    "input_type": "text",
    "tokenizer": "EleutherAI/gpt-neox-20b",
}


def write_manifest(tmp_path, data):
    """
    Write a manifest dict to a temporary YAML file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest temporary directory.
    data : dict
        Manifest data to write.

    Returns
    -------
    str
        Path to the written YAML file.
    """
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.dump(data))
    return str(path)


class TestLoadValidManifest:
    """
    Tests for successfully loading a valid manifest.
    """

    def test_load_valid_manifest(self, tmp_path):
        """
        A valid manifest YAML produces a ModelManifest with all fields set.
        """
        path = write_manifest(tmp_path, VALID_MANIFEST_DATA)
        manifest = load_manifest(path)

        assert manifest.name == "mamba-130m"
        assert manifest.arch == "mamba"
        assert manifest.checkpoint == "state-spaces/mamba-130m-hf"
        assert manifest.layers == 24
        assert manifest.hidden_dim == 768
        assert manifest.state_dim == 16
        assert manifest.input_type == "text"
        assert manifest.tokenizer == "EleutherAI/gpt-neox-20b"

    def test_manifest_is_frozen(self, tmp_path):
        """
        ModelManifest instances are immutable.
        """
        path = write_manifest(tmp_path, VALID_MANIFEST_DATA)
        manifest = load_manifest(path)

        with pytest.raises(AttributeError):
            manifest.name = "something-else"


class TestMissingFields:
    """
    Tests for missing required fields in the manifest.
    """

    @pytest.mark.parametrize(
        "field",
        ["name", "checkpoint"],
    )
    def test_missing_required_field(self, tmp_path, field):
        """
        Each missing required field raises ManifestError with the field name.
        """
        data = VALID_MANIFEST_DATA.copy()
        del data[field]
        path = write_manifest(tmp_path, data)

        with pytest.raises(ManifestError, match=field):
            load_manifest(path)


class TestInvalidValues:
    """
    Tests for invalid field values in the manifest.
    """

    def test_unsupported_arch(self, tmp_path):
        """
        An unsupported architecture raises ManifestError.
        """
        data = {**VALID_MANIFEST_DATA, "arch": "rnn"}
        path = write_manifest(tmp_path, data)

        with pytest.raises(ManifestError, match="arch"):
            load_manifest(path)

    def test_unsupported_input_type(self, tmp_path):
        """
        An unsupported input type raises ManifestError.
        """
        data = {**VALID_MANIFEST_DATA, "input_type": "video"}
        path = write_manifest(tmp_path, data)

        with pytest.raises(ManifestError, match="input_type"):
            load_manifest(path)

    def test_layers_zero(self, tmp_path):
        """
        Zero layers raises ManifestError.
        """
        data = {**VALID_MANIFEST_DATA, "layers": 0}
        path = write_manifest(tmp_path, data)

        with pytest.raises(ManifestError, match="layers"):
            load_manifest(path)

    def test_layers_negative(self, tmp_path):
        """
        Negative layers raises ManifestError.
        """
        data = {**VALID_MANIFEST_DATA, "layers": -1}
        path = write_manifest(tmp_path, data)

        with pytest.raises(ManifestError, match="layers"):
            load_manifest(path)

    def test_name_with_spaces(self, tmp_path):
        """
        A name containing spaces raises ManifestError.
        """
        data = {**VALID_MANIFEST_DATA, "name": "my model"}
        path = write_manifest(tmp_path, data)

        with pytest.raises(ManifestError, match="name"):
            load_manifest(path)


class TestManifestFromDict:
    """
    Tests for constructing a ModelManifest directly from a dict,
    bypassing the file-loading path.
    """

    def test_valid_dict_produces_manifest(self):
        """
        A valid dict produces a ModelManifest with all fields set.
        """
        manifest = manifest_from_dict(VALID_MANIFEST_DATA)

        assert manifest.name == "mamba-130m"
        assert manifest.checkpoint == "state-spaces/mamba-130m-hf"

    def test_invalid_dict_raises_manifest_error(self):
        """
        An invalid dict raises ManifestError, same as the file-loading path.
        """
        data = {**VALID_MANIFEST_DATA, "arch": "rnn"}

        with pytest.raises(ManifestError, match="arch"):
            manifest_from_dict(data)


class TestFileErrors:
    """
    Tests for file-level errors.
    """

    def test_file_not_found(self):
        """
        A nonexistent file path raises ManifestError.
        """
        with pytest.raises(ManifestError, match="not found"):
            load_manifest("/nonexistent/path/manifest.yaml")


class TestOptionalFields:
    """
    Tests for fields that have defaults and for their validation.
    """

    def test_defaults(self):
        """
        A manifest with only a name and checkpoint gets safe defaults.
        """
        manifest = manifest_from_dict({"name": "m", "checkpoint": "org/model"})

        assert manifest.arch == "auto"
        assert manifest.quant == "q8"
        assert manifest.max_context == 2048
        assert manifest.wire_dtype == "f32"
        assert manifest.sha256 == {}
        assert manifest.layers is None

    @pytest.mark.parametrize("quant", ["f32", "f16", "q8", "q4"])
    def test_supported_quantizations(self, quant):
        """
        Every storage format is accepted.

        Parameters
        ----------
        quant : str
            A quantization name.
        """
        data = {**VALID_MANIFEST_DATA, "quant": quant}

        assert manifest_from_dict(data).quant == quant

    @pytest.mark.parametrize(
        "field,value",
        [
            ("quant", "q2"),
            ("wire_dtype", "int8"),
            ("input_type", "audio"),
            ("max_context", 0),
            ("max_context", 10**9),
            ("max_context", True),
            ("layers", "many"),
            ("checkpoint", ""),
            ("checkpoint", "a" * 600),
            ("sha256", {"model.safetensors": "short"}),
            ("sha256", {"../escape.safetensors": "0" * 64}),
            ("sha256", ["not", "a", "map"]),
        ],
    )
    def test_invalid_values_are_rejected(self, field, value):
        """
        Out-of-range or wrongly typed values raise ManifestError.

        Parameters
        ----------
        field : str
            Manifest field.
        value : object
            An invalid value for it.
        """
        with pytest.raises(ManifestError):
            manifest_from_dict({**VALID_MANIFEST_DATA, field: value})

    @pytest.mark.parametrize(
        "name", ["a/b", "../x", "-lead", "", "x" * 65, "sp ace", "semi;colon"]
    )
    def test_unsafe_names_are_rejected(self, name):
        """
        Names that could break URLs, paths or logs are refused.

        Parameters
        ----------
        name : str
            An unacceptable model name.
        """
        with pytest.raises(ManifestError, match="name"):
            manifest_from_dict({**VALID_MANIFEST_DATA, "name": name})

    def test_digests_are_lowercased(self):
        """
        Digest values are normalised for comparison.
        """
        data = {**VALID_MANIFEST_DATA, "sha256": {"model.safetensors": "AB" * 32}}

        assert manifest_from_dict(data).sha256["model.safetensors"] == "ab" * 32

    def test_non_mapping_is_rejected(self):
        """
        A manifest that is not a mapping raises ManifestError.
        """
        with pytest.raises(ManifestError, match="mapping"):
            manifest_from_dict(["name"])

    def test_invalid_yaml_is_reported(self, tmp_path):
        """
        Unparseable YAML raises ManifestError instead of a YAML error.
        """
        path = tmp_path / "m.yaml"
        path.write_text("name: [unclosed")

        with pytest.raises(ManifestError, match="valid YAML"):
            load_manifest(str(path))
