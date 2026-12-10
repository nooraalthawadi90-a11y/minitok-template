r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": false}
  ]
}

(The examples above are JSON text: "\\*" in the JSON file is the two-character
regex \* after JSON decoding, and "\t" / "\n" are real tab / newline chars.)

Regex syntax (a small extension of Sipser §1.3):
  literals          any character that is not an operator ( | * ( ) \ ) stands
                    for itself, e.g. letters, digits, space, _ . + - / = < >
  \c                escape: a backslash followed by ANY character c is the
                    literal c (\* is a literal asterisk, \( a literal paren,
                    \+ and \- are simply + and -)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  <name>            '<' followed by one or more letters and then '>' is a
                    shorthand class; any name other than letter/digit is an
                    error (e.g. <word>). A '<' NOT of this form (as in "<|>"
                    or "<=") is a literal '<'.
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    How to tell them apart: a `Path` object is always a file path. A `str`
    whose first non-whitespace character is '{' is JSON text; any other
    `str` is a file path. (So "{not json" is malformed JSON -> SpecError,
    and a missing file may raise OSError or SpecError.)

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    if type(source) == str:
        clear = source.strip()
        if clear == "" or clear[0] not in "{[":
            with open(source, "r", encoding="utf-8") as file:
                text = file.read()
        else:
            text = source

    elif isinstance(source, Path):
        with open(source, "r", encoding="utf-8") as file:
            text = file.read()

    else:
        raise SpecError("Source must be a file or JSON string")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise SpecError("Malformed JSON")

    if type(data) != dict:
        raise SpecError("Must be a JSON object")

    if "tokens" not in data or type(data["tokens"]) != list or len(data["tokens"]) == 0:
        raise SpecError("Missing or empty 'tokens' list")

    seen = set()
    valid_tokens = []

    for item in data["tokens"]:
        if type(item) != dict:
            raise SpecError("Each token entry must be a JSON object")

        if "name" in item and type(item["name"]) == str and item["name"] != "":
            if item["name"] in seen:
                raise SpecError("Duplicate token names")
            else:
                seen.add(item["name"])
        else:
            raise SpecError("Invalid token name (not a string) or empty")

        if "regex" in item and type(item["regex"]) == str and item["regex"] != "":
            regex = item["regex"]
            i = 0
            counter = 0
            rlength = len(regex)
            while i < rlength:
                if regex[i] == "\\":
                    if i + 1 >= rlength:
                        raise SpecError("Trailing backslash in regex")
                    i += 2
                    continue

                elif regex[i] == "(":
                    counter += 1
                    if i + 1 < rlength and regex[i + 1] == ")":
                        raise SpecError("Empty group () is not allowed")

                elif regex[i] == ")":
                    counter -= 1
                    if counter < 0:
                        raise SpecError("Unbalanced parentheses")

                elif regex[i] == "<":
                    j = i + 1
                    while j < rlength and regex[j].isalpha():
                        j += 1
                    if j > i + 1 and j < rlength and regex[j] == ">":
                        tag = regex[i:j + 1]
                        if tag not in ("<letter>", "<digit>"):
                            raise SpecError(f"Unknown shorthand class: {tag}")
                        i = j + 1
                        continue

                i += 1

            if counter != 0:
                raise SpecError("Unbalanced parentheses")
        else:
            raise SpecError("Missing or empty regex string")

        skip = item.get("skip", False)
        if type(skip) != bool:
            raise SpecError("Skip is not a boolean")

        valid_tokens.append(TokenClass(name=item["name"], regex=item["regex"], skip=skip))

    return TokenSpec(tokens=valid_tokens)

    raise NotImplementedError("load_spec is not implemented yet (Part A1)")
