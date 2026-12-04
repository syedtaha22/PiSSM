"""
Request bodies of the HTTP API.
"""

from pydantic import BaseModel, Field

from orchestrator.api.settings import DEFAULT_MAX_NEW_TOKENS


class ModelSubmission(BaseModel):
    """
    Request body for submitting a model manifest.

    Parameters
    ----------
    manifest_yaml : str
        Raw YAML content of the model manifest.
    """

    manifest_yaml: str = Field(max_length=65536)


class InferSubmission(BaseModel):
    """
    Request body for generation on a registered model.

    Parameters
    ----------
    model_name : str
        Name of a registered model.
    input : str
        Prompt text.
    max_new_tokens : int
        Most tokens to generate.
    stream : bool
        Respond with newline-delimited JSON, one line per piece of text
        and a final result line, instead of one JSON object.
    temperature : float
        Zero is greedy decoding.
    top_k : int
        Keep only the k most likely tokens. Zero disables.
    top_p : float
        Nucleus threshold.
    min_p : float
        Drop tokens below this fraction of the best probability.
    repetition_penalty : float
        Values above one discourage repeats.
    seed : int
        Sampling seed. Zero draws a random one.
    stop : list[str]
        Strings that end generation and are not returned.
    speculate_k : int
        Most tokens to draft ahead per step, zero disables speculative decoding.
    prefix_cache : bool
        Start from a saved state when the prompt begins like an earlier one.
    """

    model_name: str = Field(min_length=1, max_length=128)
    input: str = Field(max_length=200_000)
    max_new_tokens: int = Field(DEFAULT_MAX_NEW_TOKENS, ge=1, le=65536)
    stream: bool = False
    temperature: float = Field(0.0, ge=0.0, le=10.0)
    top_k: int = Field(0, ge=0, le=100000)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    min_p: float = Field(0.0, ge=0.0, lt=1.0)
    repetition_penalty: float = Field(1.0, gt=0.0, le=10.0)
    seed: int = Field(0, ge=0, lt=2**62)
    stop: list[str] = Field(default_factory=list, max_length=8)
    speculate_k: int = Field(4, ge=0, le=8)
    prefix_cache: bool = True
