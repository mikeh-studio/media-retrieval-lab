"""Readable text from a grounded answer's JSON while it is still arriving."""

from __future__ import annotations

_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_REPLACEMENT = "\ufffd"


class AnswerTextStream:
    """Decode the top-level ``answer`` string from JSON deltas split anywhere.

    Text before the first bracket, such as a code fence, is skipped. This only
    previews the answer, so malformed JSON ends the preview instead of raising.
    """

    def __init__(self):
        self._closers = []
        self._done = False
        self._in_string = False
        self._expect_key = False
        self._is_key = False
        self._emit = False
        self._key = ""
        self._escape = ""
        self._high_surrogate = ""

    def feed(self, delta: str) -> str:
        """Return the answer text completed by this delta, or an empty string."""
        pieces = []
        for char in delta:
            if self._done:
                break
            if self._in_string:
                pieces.append(self._string_char(char))
            else:
                self._structure_char(char)
        return "".join(pieces)

    def _structure_char(self, char):
        if char in "{[":
            self._closers.append("}" if char == "{" else "]")
            self._expect_key = self._closers == ["}"]
        elif not self._closers:
            return
        elif char in "}]":
            self._done = self._closers.pop() != char or not self._closers
        elif char == '"':
            self._in_string = True
            top_level = self._closers == ["}"]
            self._is_key = top_level and self._expect_key
            self._emit = top_level and not self._expect_key and self._key == "answer"
            if self._is_key:
                self._key = ""
        elif self._closers == ["}"] and char in ":,":
            self._expect_key = char == ","

    def _string_char(self, char):
        if self._escape:
            text = self._escaped_char(char)
        elif char == "\\":
            self._escape = char
            return ""
        elif char == '"':
            self._in_string = False
            # The first answer is complete; nothing after it is previewed.
            self._done = self._emit
            text = self._joined("")
        else:
            text = self._joined(char)
        if self._is_key:
            self._key += text
        return text if self._emit else ""

    def _escaped_char(self, char):
        self._escape += char
        if self._escape[1] != "u":
            self._escape = ""
            return self._joined(_ESCAPES.get(char, char))
        if len(self._escape) > 2 and char not in _HEX_DIGITS:
            self._done = True
            return ""
        if len(self._escape) < 6:
            return ""
        unit = chr(int(self._escape[2:], 16))
        self._escape = ""
        if "\ud800" <= unit <= "\udbff":
            text = self._joined("")
            self._high_surrogate = unit
            return text
        if "\udc00" <= unit <= "\udfff":
            if not self._high_surrogate:
                return _REPLACEMENT
            pair = self._high_surrogate + unit
            self._high_surrogate = ""
            return pair.encode("utf-16", "surrogatepass").decode("utf-16")
        return self._joined(unit)

    def _joined(self, text):
        """Append ``text``, replacing a high surrogate that never got its pair."""
        if not self._high_surrogate:
            return text
        self._high_surrogate = ""
        return _REPLACEMENT + text
