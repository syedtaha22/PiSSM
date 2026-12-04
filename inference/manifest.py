"""
Model manifest parsing and validation.

A manifest names a model and says where its weights live. Architecture,
layer count and dimensions come from the checkpoint's config.json, so a
manifest only needs a name and a checkpoint. Optional fields choose the
weight quantization, the context bound, the activation wire type and
SHA-256 digests that the weight files must match. Declared dimensions are
checked against the config when the model is loaded.
"""

import re
from dataclasses import dataclass, field

import yaml

from inference.native import QUANT_NAMES

SUPPORTED_ARCHITECTURES = ("auto", "mamba", "llm-transformer")
SUPPORTED_INPUT_TYPES = ("text",)
SUPPORTED_WIRE_DTYPES = ("f32", "f16")
REQUIRED_FIELDS = ("name", "checkpoint")

DEFAULT_QUANT = "q8"
DEFAULT_MAX_CONTEXT = 2048
MIN_MAX_CONTEXT = 8
MAX_MAX_CONTEXT = 1 << 20

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_FILE_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,200}\.safetensors$")
_OPTIONAL_DIMS = ("layers", "hidden_dim", "state_dim")


class ManifestError(Exception):
    """
    Raised when a model manifest is invalid or cannot be loaded.
    """


@dataclass(frozen=True)
class ModelManifest:
    """
    Immutable, validated manifest.

    Parameters
    ----------
    name : str
        Unique model name made of letters, digits, dots, dashes and
        underscores.
    checkpoint : str
        Local directory or Hugging Face repo id holding the weights.
    arch : str
        "mamba", "llm-transformer", or "auto" to read it from the config.
    tokenizer : str
        Path or repo id of a tokenizer. Empty uses the checkpoint's own
        tokenizer.json.
    input_type : str
        Input kind. Only "text" is supported.
    quant : str
        Weight storage: "f32", "f16", "q8" or "q4".
    max_context : int
        Longest sequence a session may reach.
    wire_dtype : str
        Activation type between workers: "f32" or "f16".
    sha256 : dict[str, str]
        Expected SHA-256 digests by weight file name.
    layers : int or None
        Declared layer count, checked against the config.
    hidden_dim : int or None
        Declared hidden size, checked against the config.
    state_dim : int or None
        Declared state size, checked against the config.
    """

    name: str
    checkpoint: str
    arch: str = "auto"
    tokenizer: str = ""
    input_type: str = "text"
    quant: str = DEFAULT_QUANT
    max_context: int = DEFAULT_MAX_CONTEXT
    wire_dtype: str = "f32"
    sha256: dict = field(default_factory=dict, compare=False)
    layers: int | None = None
    hidden_dim: int | None = None
    state_dim: int | None = None


def validate_manifest(data) -> None:
    """
    Validate a manifest data dictionary.

    Parameters
    ----------
    data : dict
        The parsed YAML or JSON data.

    Raises
    ------
    ManifestError
        If a required field is missing, a value is unsupported or out of
        range, or a field has the wrong type.
    """
    if not isinstance(data, dict):
        raise ManifestError("Manifest must be a mapping of fields")
    for name in REQUIRED_FIELDS:
        if name not in data:
            raise ManifestError(f"Missing required field: {name}")

    if not isinstance(data["name"], str) or not _NAME_RE.match(data["name"]):
        raise ManifestError(
            "Field 'name' must be 1 to 64 letters, digits, dots, dashes or underscores, "
            f"got {data['name']!r}"
        )
    checkpoint = data["checkpoint"]
    if (
        not isinstance(checkpoint, str)
        or not checkpoint
        or len(checkpoint) > 512
        or "\0" in checkpoint
    ):
        raise ManifestError(
            "Field 'checkpoint' must be a non-empty string of at most 512 characters"
        )

    arch = data.get("arch", "auto")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ManifestError(
            f"Unsupported arch: '{arch}'. Must be one of {SUPPORTED_ARCHITECTURES}"
        )
    input_type = data.get("input_type", "text")
    if input_type not in SUPPORTED_INPUT_TYPES:
        raise ManifestError(
            f"Unsupported input_type: '{input_type}'. Must be one of {SUPPORTED_INPUT_TYPES}"
        )
    quant = data.get("quant", DEFAULT_QUANT)
    if quant not in QUANT_NAMES:
        raise ManifestError(
            f"Unsupported quant: '{quant}'. Must be one of {tuple(QUANT_NAMES)}"
        )
    wire = data.get("wire_dtype", "f32")
    if wire not in SUPPORTED_WIRE_DTYPES:
        raise ManifestError(
            f"Unsupported wire_dtype: '{wire}'. Must be one of {SUPPORTED_WIRE_DTYPES}"
        )
    tokenizer = data.get("tokenizer", "")
    if not isinstance(tokenizer, str) or len(tokenizer) > 512 or "\0" in tokenizer:
        raise ManifestError(
            "Field 'tokenizer' must be a string of at most 512 characters"
        )

    ctx = data.get("max_context", DEFAULT_MAX_CONTEXT)
    if (
        not isinstance(ctx, int)
        or isinstance(ctx, bool)
        or not MIN_MAX_CONTEXT <= ctx <= MAX_MAX_CONTEXT
    ):
        raise ManifestError(
            f"Field 'max_context' must be an integer from {MIN_MAX_CONTEXT} to {MAX_MAX_CONTEXT}, "
            f"got {ctx!r}"
        )
    for dim in _OPTIONAL_DIMS:
        value = data.get(dim)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            raise ManifestError(
                f"Field '{dim}' must be a positive integer, got {value!r}"
            )

    digests = data.get("sha256", {})
    if not isinstance(digests, dict):
        raise ManifestError("Field 'sha256' must map weight file names to digests")
    for filename, digest in digests.items():
        if not isinstance(filename, str) or not _FILE_RE.match(filename):
            raise ManifestError(
                f"sha256 key {filename!r} is not a safetensors file name"
            )
        if not isinstance(digest, str) or not _SHA_RE.match(digest):
            raise ManifestError(
                f"sha256 value for {filename} must be 64 hexadecimal characters"
            )


def manifest_from_dict(data: dict) -> ModelManifest:
    """
    Validate a manifest dictionary and construct a ModelManifest.

    Parameters
    ----------
    data : dict
        The parsed manifest data, from YAML or JSON.

    Returns
    -------
    ModelManifest
        The validated manifest.

    Raises
    ------
    ManifestError
        If validation fails.
    """
    validate_manifest(data)
    return ModelManifest(
        name=data["name"],
        checkpoint=data["checkpoint"],
        arch=data.get("arch", "auto"),
        tokenizer=data.get("tokenizer", ""),
        input_type=data.get("input_type", "text"),
        quant=data.get("quant", DEFAULT_QUANT),
        max_context=data.get("max_context", DEFAULT_MAX_CONTEXT),
        wire_dtype=data.get("wire_dtype", "f32"),
        sha256={k: v.lower() for k, v in data.get("sha256", {}).items()},
        layers=data.get("layers"),
        hidden_dim=data.get("hidden_dim"),
        state_dim=data.get("state_dim"),
    )


def load_manifest(path: str) -> ModelManifest:
    """
    Load and validate a model manifest from a YAML file.

    Parameters
    ----------
    path : str
        Path to the manifest YAML file.

    Returns
    -------
    ModelManifest
        The validated manifest.

    Raises
    ------
    ManifestError
        If the file is missing or unparseable, or validation fails.
    """
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        raise ManifestError(f"Manifest file not found: {path}")
    except yaml.YAMLError as err:
        raise ManifestError(f"Manifest is not valid YAML: {err}") from err
    return manifest_from_dict(data)
