"""
Incremental detokenization with stop strings.
"""


class TextStream:
    """
    Turns generated token ids into text deltas and applies stop strings.

    Parameters
    ----------
    tokenizer : tokenizers.Tokenizer
        Used to decode.
    stops : list[str]
        Stop strings.
    """

    def __init__(self, tokenizer, stops: list) -> None:
        self._tok = tokenizer
        self._stops = [s for s in stops if s]
        self._hold = max((len(s) for s in self._stops), default=1) - 1
        self._ids: list = []
        # Only the ids from _prefix on are decoded again for each token, so the cost of a
        # token does not grow with the length of the output.
        self._prefix = 0
        self._read = 0
        self._full = ""
        self._emitted = 0
        self.text = ""

    def _decode(self, start: int, stop: int | None = None) -> str:
        """
        Decode a range of the ids.

        Parameters
        ----------
        start : int
            Index of the first id.
        stop : int or None
            Index after the last id, or None for the end.

        Returns
        -------
        str
            The text.
        """
        return self._tok.decode(self._ids[start:stop], skip_special_tokens=True)

    def _advance(self) -> str:
        """
        Decode the newest token and return the text it completes.

        Returns
        -------
        str
            New text, or an empty string while the token ends in the middle of a character.
        """
        before = self._decode(self._prefix, self._read)
        after = self._decode(self._prefix)
        if len(after) <= len(before) or after.endswith("\ufffd"):
            return ""
        self._prefix = self._read
        self._read = len(self._ids)
        return after[len(before) :]

    def push(self, token_id: int) -> tuple[str, bool]:
        """
        Add one token.

        Parameters
        ----------
        token_id : int
            The generated token.

        Returns
        -------
        tuple[str, bool]
            Text that can be shown now, and True if a stop string was
            reached (the text before it is still returned).
        """
        self._ids.append(token_id)
        self._full += self._advance()
        full = self._full
        for stop in self._stops:
            idx = full.find(stop, max(0, self._emitted - len(stop)))
            if idx != -1:
                out = full[self._emitted : idx]
                self.text += out
                self._emitted = idx
                return out, True
        safe = len(full) - self._hold
        if safe > self._emitted:
            out = full[self._emitted : safe]
            self._emitted = safe
            self.text += out
            return out, False
        return "", False

    def flush(self) -> str:
        """
        Emit text that was held back for stop-string matching.

        Returns
        -------
        str
            The remaining text.
        """
        tail = self._decode(self._prefix)
        before = self._decode(self._prefix, self._read)
        self._full += tail[len(before) :]
        out = self._full[self._emitted :]
        self._emitted = len(self._full)
        self.text += out
        return out
