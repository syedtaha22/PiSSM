"""
Tests for chat prompt construction.

Covers message validation, template selection and rendering, special
token handling, error reporting from templates, and the sandbox that
stops a template from reaching Python internals.
"""

import pytest

from orchestrator.chat import (
    ChatError,
    load_tokenizer_config,
    normalise_messages,
    pick_template,
    render_chat,
)

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class TestNormaliseMessages:
    """
    Validation and flattening.
    """

    def test_plain_messages_pass_through(self):
        """
        String content is kept as is.
        """
        out = normalise_messages([{"role": "user", "content": "hi"}])

        assert out == [{"role": "user", "content": "hi"}]

    def test_text_parts_are_joined(self):
        """
        Structured content is flattened to one string.
        """
        parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]

        assert (
            normalise_messages([{"role": "user", "content": parts}])[0]["content"]
            == "ab"
        )

    @pytest.mark.parametrize(
        "messages",
        [
            [],
            [{"role": "robot", "content": "x"}],
            [{"content": "x"}],
            ["not a dict"],
            [{"role": "user", "content": 5}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}],
            [{"role": "user", "content": "x"}] * 300,
        ],
    )
    def test_invalid_messages_are_rejected(self, messages):
        """
        Unknown roles, non-text content and bad sizes raise ChatError.

        Parameters
        ----------
        messages : list
            An invalid message list.
        """
        with pytest.raises(ChatError):
            normalise_messages(messages)


class TestRender:
    """
    Template rendering.
    """

    def test_renders_roles_and_opens_the_assistant_turn(self):
        """
        Messages are laid out by the template and the assistant turn is opened.
        """
        text = render_chat(
            CHATML,
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
            {},
        )

        assert text == (
            "<|im_start|>system\nbe brief<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    @pytest.mark.parametrize(
        "bos",
        ["<s>", {"content": "<s>", "lstrip": False}],
    )
    def test_special_tokens_may_be_strings_or_dicts(self, bos):
        """
        bos_token is read from either config form.

        Parameters
        ----------
        bos : str or dict
            The config's bos_token entry.
        """
        out = render_chat(
            "{{ bos_token }}{{ eos_token }}",
            [],
            {"bos_token": bos, "eos_token": "</s>"},
        )

        assert out == "<s></s>"

    def test_template_can_raise_an_error(self):
        """
        raise_exception in a template becomes a ChatError.
        """
        template = "{{ raise_exception('roles must alternate') }}"

        with pytest.raises(ChatError, match="roles must alternate"):
            render_chat(template, [], {})

    def test_invalid_template_syntax(self):
        """
        A template that does not parse becomes a ChatError.
        """
        with pytest.raises(ChatError):
            render_chat("{% if %}", [], {})

    def test_sandbox_blocks_attribute_escapes(self):
        """
        A template cannot walk to Python internals.
        """
        with pytest.raises(ChatError):
            render_chat("{{ ''.__class__.__mro__[1].__subclasses__() }}", [], {})


class TestConfigHelpers:
    """
    Reading tokenizer_config.json.
    """

    def test_string_template(self):
        """
        A string chat_template is returned.
        """
        assert pick_template({"chat_template": "T"}) == "T"

    def test_named_templates_prefer_default(self):
        """
        With several named templates, "default" is chosen.
        """
        config = {
            "chat_template": [
                {"name": "rag", "template": "R"},
                {"name": "default", "template": "D"},
            ]
        }

        assert pick_template(config) == "D"

    def test_no_template(self):
        """
        A config without a template gives None.
        """
        assert pick_template({}) is None

    def test_missing_and_invalid_files(self, tmp_path):
        """
        A missing or unparseable file reads as an empty config.
        """
        bad = tmp_path / "tokenizer_config.json"
        bad.write_text("{not json")

        assert load_tokenizer_config(None) == {}
        assert load_tokenizer_config(tmp_path / "absent.json") == {}
        assert load_tokenizer_config(bad) == {}
