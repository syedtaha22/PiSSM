"""
Chat prompt construction from a model's chat template.

Hugging Face checkpoints ship a Jinja template in tokenizer_config.json
that turns a list of role and content messages into the prompt text the
model was trained on. The template is rendered in a sandbox with no
access to the file system or to Python internals.
"""

import json
from pathlib import Path

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

MAX_MESSAGES = 256
ROLES = ("system", "user", "assistant", "tool")


class ChatError(ValueError):
    """
    Raised when messages are invalid or a template cannot be rendered.
    """


def load_tokenizer_config(path: Path | None) -> dict:
    """
    Read tokenizer_config.json if it exists.

    Parameters
    ----------
    path : pathlib.Path or None
        Location of the file.

    Returns
    -------
    dict
        The parsed config, or an empty dict if the file is missing or
        unreadable.
    """
    if path is None or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _token_text(value) -> str:
    """
    Text of a special token entry, which may be a string or a dict.

    Parameters
    ----------
    value : object
        The tokenizer_config value.

    Returns
    -------
    str
        The token text, or an empty string.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return ""


def pick_template(config: dict) -> str | None:
    """
    Choose the chat template from a tokenizer config.

    Parameters
    ----------
    config : dict
        Parsed tokenizer_config.json.

    Returns
    -------
    str or None
        The template, preferring the one named "default" when several
        are listed, or None if there is none.
    """
    template = config.get("chat_template")
    if isinstance(template, str):
        return template
    if isinstance(template, list):
        named = {
            t.get("name"): t.get("template") for t in template if isinstance(t, dict)
        }
        return named.get("default") or next(iter(named.values()), None)
    return None


def normalise_messages(messages: list) -> list[dict]:
    """
    Validate chat messages and flatten structured content to text.

    Parameters
    ----------
    messages : list
        Items with "role" and "content". Content may be a string or a
        list of parts with "text" entries.

    Returns
    -------
    list[dict]
        Messages with plain string content.

    Raises
    ------
    ChatError
        If there are too many or no messages, a role is unknown, or
        content is not text.
    """
    if not messages or len(messages) > MAX_MESSAGES:
        raise ChatError(f"messages must hold between 1 and {MAX_MESSAGES} items")
    out = []
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in ROLES:
            raise ChatError(f"each message needs a role from {ROLES}")
        content = item.get("content", "")
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict) or part.get("type", "text") != "text":
                    raise ChatError("only text content parts are supported")
                parts.append(str(part.get("text", "")))
            content = "".join(parts)
        if not isinstance(content, str):
            raise ChatError("message content must be text")
        out.append({"role": item["role"], "content": content})
    return out


def render_chat(template: str, messages: list[dict], config: dict) -> str:
    """
    Render a conversation into prompt text and open the assistant turn.

    Parameters
    ----------
    template : str
        The Jinja chat template.
    messages : list[dict]
        Normalised messages.
    config : dict
        The tokenizer config, which supplies bos_token and eos_token.

    Returns
    -------
    str
        The prompt text.

    Raises
    ------
    ChatError
        If the template raises an error or is invalid.
    """

    def raise_exception(message):
        raise ChatError(f"chat template: {message}")

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    try:
        return env.from_string(template).render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=_token_text(config.get("bos_token")),
            eos_token=_token_text(config.get("eos_token")),
        )
    except ChatError:
        raise
    except TemplateError as err:
        raise ChatError(f"chat template failed: {err}") from err
