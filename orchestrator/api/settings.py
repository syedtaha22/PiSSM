"""
Operational limits and constants of the HTTP API.
"""

import importlib.metadata
from dataclasses import dataclass, field

try:
    VERSION = importlib.metadata.version("pissm")
except importlib.metadata.PackageNotFoundError:
    VERSION = "unknown"

DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_LOAD_WAIT_TIMEOUT_S = 900.0
STATUS_POLL_INTERVAL_S = 0.05
DEV_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]


@dataclass
class HttpSettings:
    """
    Operational limits for the HTTP API.

    Parameters
    ----------
    cors_origins : list[str]
        Origins allowed to call the API from a browser.
    max_body_bytes : int
        Largest accepted request body.
    max_concurrent_generations : int
        Generations that may run at once. Excess requests get 429.
    max_new_tokens : int
        Upper bound on max_new_tokens.
    max_prompt_chars : int
        Longest accepted prompt.
    allow_download : bool
        Permit repo-id checkpoints and tokenizers to be fetched.
    max_recoveries : int
        How many times one generation may be resumed on a new set of nodes
        after a worker is lost. Zero disables recovery.
    """

    cors_origins: list = field(default_factory=lambda: list(DEV_ORIGINS))
    max_body_bytes: int = 1 << 20
    max_concurrent_generations: int = 4
    max_new_tokens: int = 4096
    max_prompt_chars: int = 200_000
    allow_download: bool = True
    max_recoveries: int = 1
