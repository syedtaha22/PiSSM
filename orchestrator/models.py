"""
Model resolution on the orchestrator.

The orchestrator never reads weights. It reads a model's config.json to
build the ModelSpec used for planning, and loads the tokenizer that
turns text into token ids and back. Both are small, so orchestrator
memory does not grow with model size.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from inference.checkpoint import CheckpointError, CheckpointSource
from inference.manifest import ModelManifest
from inference.spec import ModelSpec, UnsupportedModelError, spec_from_config
from orchestrator.chat import load_tokenizer_config, pick_template

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
_ARCH_OF_FAMILY = {"mamba": "mamba", "llama": "llm-transformer"}


class ModelResolutionError(RuntimeError):
    """
    Raised when a manifest cannot be resolved to a usable model.
    """


@dataclass
class ModelInfo:
    """
    Everything the orchestrator needs to plan and serve a model.

    Parameters
    ----------
    manifest : ModelManifest
        The model's manifest.
    spec : ModelSpec
        Architecture description from the config.
    config_json : bytes
        The raw config.json, forwarded to workers.
    tokenizer : tokenizers.Tokenizer
        Text to token id conversion.
    tokenizer_config : dict
        The checkpoint's tokenizer_config.json, empty if it has none.
    chat_template : str or None
        The Jinja chat template, if the model ships one.
    """

    manifest: ModelManifest
    spec: ModelSpec
    config_json: bytes
    tokenizer: Tokenizer
    tokenizer_config: dict = None
    chat_template: str | None = None


def _check_declared(manifest: ModelManifest, spec: ModelSpec) -> None:
    """
    Compare a manifest's declared fields with the config.

    Parameters
    ----------
    manifest : ModelManifest
        The manifest.
    spec : ModelSpec
        The spec read from the config.

    Raises
    ------
    ModelResolutionError
        If a declared value disagrees with the config.
    """
    expected_arch = _ARCH_OF_FAMILY[spec.arch]
    if manifest.arch not in ("auto", expected_arch):
        raise ModelResolutionError(
            f"manifest says arch '{manifest.arch}' but the checkpoint is a {spec.family} "
            f"model ('{expected_arch}')"
        )
    checks = (
        ("layers", manifest.layers, spec.n_layers),
        ("hidden_dim", manifest.hidden_dim, spec.d_model),
        (
            "state_dim",
            manifest.state_dim,
            spec.d_state if spec.arch == "mamba" else None,
        ),
    )
    for name, declared, actual in checks:
        if declared is not None and actual is not None and declared != actual:
            raise ModelResolutionError(
                f"manifest declares {name}={declared} but the checkpoint has {actual}"
            )


def _load_tokenizer(manifest: ModelManifest, source: CheckpointSource) -> Tokenizer:
    """
    Load the tokenizer a manifest asks for.

    Parameters
    ----------
    manifest : ModelManifest
        The manifest.
    source : CheckpointSource
        The resolved checkpoint, used when the manifest names no tokenizer.

    Returns
    -------
    tokenizers.Tokenizer
        The tokenizer.

    Raises
    ------
    ModelResolutionError
        If no tokenizer can be found or loaded.
    """
    ref = manifest.tokenizer
    try:
        if not ref:
            path = source.tokenizer_path()
            if path is None:
                raise ModelResolutionError(
                    "the checkpoint has no tokenizer.json and the manifest names no tokenizer"
                )
            return Tokenizer.from_file(str(path))
        if os.path.isdir(ref):
            return Tokenizer.from_file(str(Path(ref) / "tokenizer.json"))
        if os.path.isfile(ref):
            return Tokenizer.from_file(ref)
        if _REPO_ID_RE.match(ref):
            return Tokenizer.from_pretrained(ref)
    except ModelResolutionError:
        raise
    except Exception as err:
        raise ModelResolutionError(f"cannot load tokenizer '{ref}': {err}") from err
    raise ModelResolutionError(f"tokenizer '{ref}' is neither a path nor a repo id")


def _tokenizer_config(manifest: ModelManifest, source: CheckpointSource) -> dict:
    """
    Read tokenizer_config.json from wherever the tokenizer comes from.

    Parameters
    ----------
    manifest : ModelManifest
        The manifest.
    source : CheckpointSource
        The resolved checkpoint.

    Returns
    -------
    dict
        The parsed config, empty if there is none.
    """
    ref = manifest.tokenizer
    path = None
    if not ref:
        path = source.optional_file("tokenizer_config.json")
    elif os.path.isdir(ref):
        path = Path(ref) / "tokenizer_config.json"
    elif os.path.isfile(ref):
        path = Path(ref).with_name("tokenizer_config.json")
    elif _REPO_ID_RE.match(ref):
        try:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=ref, filename="tokenizer_config.json"))
        except Exception:  # noqa: BLE001
            path = None
    return load_tokenizer_config(path)


def resolve_model(manifest: ModelManifest, allow_download: bool = True) -> ModelInfo:
    """
    Read a model's config and tokenizer.

    Parameters
    ----------
    manifest : ModelManifest
        The manifest to resolve.
    allow_download : bool
        If False, repo ids are rejected.

    Returns
    -------
    ModelInfo
        The spec, config bytes and tokenizer.

    Raises
    ------
    ModelResolutionError
        If the checkpoint, config, tokenizer or declared fields are
        unusable.
    """
    try:
        source = CheckpointSource(
            manifest.checkpoint, sha256=manifest.sha256, allow_download=allow_download
        )
        spec = spec_from_config(source.config)
    except (CheckpointError, UnsupportedModelError, KeyError, TypeError) as err:
        raise ModelResolutionError(str(err)) from err
    _check_declared(manifest, spec)
    tokenizer = _load_tokenizer(manifest, source)
    if tokenizer.get_vocab_size() > spec.vocab_size:
        raise ModelResolutionError(
            f"tokenizer has {tokenizer.get_vocab_size()} tokens but the model vocabulary "
            f"is {spec.vocab_size}"
        )
    import json

    tokenizer_config = _tokenizer_config(manifest, source)
    return ModelInfo(
        manifest=manifest,
        spec=spec,
        config_json=json.dumps(source.config).encode(),
        tokenizer=tokenizer,
        tokenizer_config=tokenizer_config,
        chat_template=pick_template(tokenizer_config),
    )


def describe_local(manifest: ModelManifest) -> dict:
    """
    Cheap description of a model from a local config, without network access.

    Parameters
    ----------
    manifest : ModelManifest
        The manifest.

    Returns
    -------
    dict
        arch, layers, hidden_dim and state_dim when the checkpoint is a
        readable local directory, otherwise an empty dict.
    """
    if not os.path.isdir(manifest.checkpoint):
        return {}
    try:
        source = CheckpointSource(manifest.checkpoint)
        spec = spec_from_config(source.config)
    except (CheckpointError, UnsupportedModelError, KeyError, TypeError):
        return {}
    return {
        "arch": _ARCH_OF_FAMILY[spec.arch],
        "layers": spec.n_layers,
        "hidden_dim": spec.d_model,
        "state_dim": spec.d_state if spec.arch == "mamba" else 0,
    }
