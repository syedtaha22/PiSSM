"""
Draft tokens for speculative decoding by looking up repeated n-grams.

Many generations repeat text that already appeared in the prompt or in
their own output, such as code, quotations, lists and structured data.
When the last few tokens match an earlier position, the tokens that
followed it are a good guess for the next ones. The model then checks
the whole guess in a single pass over its weights, which costs little
more than generating one token, and keeps the correct prefix. No draft
model is needed and the output is unchanged.
"""


class NGramDrafter:
    """
    Proposes continuations by matching the most recent n-gram earlier in the sequence.

    Parameters
    ----------
    tokens : list[int]
        The sequence so far, usually the prompt.
    max_ngram : int
        Longest suffix tried first.
    min_ngram : int
        Shortest suffix accepted. Short matches are noisy, so the default
        asks for at least two tokens.
    """

    def __init__(self, tokens: list, max_ngram: int = 3, min_ngram: int = 2) -> None:
        if not 1 <= min_ngram <= max_ngram:
            raise ValueError("need 1 <= min_ngram <= max_ngram")
        self._max = max_ngram
        self._min = min_ngram
        self.tokens: list = []
        self._index: dict = {}
        self._match: dict = {}
        self.extend(tokens)

    def append(self, token: int) -> None:
        """
        Add one token to the sequence.

        Parameters
        ----------
        token : int
            The token id.
        """
        self.tokens.append(token)
        length = len(self.tokens)
        for n in range(self._min, self._max + 1):
            if length < n:
                continue
            key = (n, tuple(self.tokens[length - n :]))
            self._match[n] = self._index.get(key)
            self._index[key] = length

    def extend(self, tokens: list) -> None:
        """
        Add several tokens.

        Parameters
        ----------
        tokens : list[int]
            Token ids in order.
        """
        for token in tokens:
            self.append(token)

    def propose(self, k: int) -> list:
        """
        Guess the next tokens.

        Parameters
        ----------
        k : int
            Most tokens to propose.

        Returns
        -------
        list[int]
            Up to k tokens that followed the latest earlier occurrence of
            the current suffix, longest suffix first. Empty if none matches.
        """
        if k <= 0:
            return []
        for n in range(self._max, self._min - 1, -1):
            end = self._match.get(n)
            if end is not None and end < len(self.tokens):
                return self.tokens[end : end + k]
        return []


def accepted_prefix(drafts: list, sampled: list) -> int:
    """
    Count how many drafted tokens the model agrees with.

    The model samples one token after the last confirmed token and one
    after each drafted token. Drafted token i is correct when it equals
    the token sampled before it.

    Parameters
    ----------
    drafts : list[int]
        The drafted tokens.
    sampled : list[int]
        The model's sampled tokens, one more than there are drafts.

    Returns
    -------
    int
        The length of the longest correct prefix of drafts.
    """
    accepted = 0
    for draft, token in zip(drafts, sampled):
        if draft != token:
            break
        accepted += 1
    return accepted
