"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char
               (operators: | * ( ) and backslash; see spec.py for '<')

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .automata import EPS, NFA




class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    if type(regex) != str or regex == "":
        raise RegexSyntaxError("Empty regex")
    
    position_re = [0]

    
    def parse_union() -> _Node:
        left = parse_concat()
        branches = [left]
        while position_re[0] < len(regex) and regex[position_re[0]] == "|":
            position_re[0] += 1
            if position_re[0] >= len(regex) or regex[position_re[0]] in "|)":
                raise RegexSyntaxError("Dangling or empty union '|'")
            branches.append(parse_concat())
        if len(branches) == 1:
            return branches[0]
        else:
            return _Node(kind="union", children=branches)



    def parse_concat() -> _Node:
        parts = []
        while position_re[0] < len(regex) and regex[position_re[0]] not in "|)":
            parts.append(parse_star())
        if len(parts) == 0:
            raise RegexSyntaxError("Empty group or expression")
        if len(parts) == 1:
            return parts[0]
        else:
            return _Node(kind="concat", children=parts)

    
    def parse_star() -> _Node:
        node = parse_atom()
        while position_re[0] < len(regex) and regex[position_re[0]] == "*":
            position_re[0] += 1
            node = _Node(kind="plus", children=[node])
        return node

    def parse_atom() -> _Node:
        if position_re[0] >= len(regex):
            raise RegexSyntaxError("Unexpected end of regex")

        current_char = regex[position_re[0]]

        if current_char == "(":
            position_re[0] += 1
            inner = parse_union()
            if position_re[0] >= len(regex) or regex[position_re[0]] != ")":
                raise RegexSyntaxError("Unbalanced parentheses '('")
            position_re[0] += 1
            return inner

        elif current_char in ")|*":
            raise RegexSyntaxError("Unexpected operator")

        elif current_char == "<":
            j = position_re[0] + 1
            while j < len(regex) and regex[j].isalpha():
                j += 1
            if j > position_re[0] + 1 and j < len(regex) and regex[j] == ">":
                tag = regex[position_re[0] + 1:j]
                if tag not in ("letter", "digit"):
                    raise RegexSyntaxError(f"Unknown shorthand: <{tag}>")
                position_re[0] = j + 1
                return _Node(kind="class", value=tag)
            position_re[0] += 1
            return _Node(kind="literal", value="<")

        elif current_char == "\\":
            if position_re[0] + 1 >= len(regex):
                raise RegexSyntaxError("Trailing backslash")
            lit = regex[position_re[0] + 1]
            position_re[0] += 2
            return _Node(kind="literal", value=lit)

        else:
            position_re[0] += 1
            return _Node(kind="literal", value=current_char)


    root = parse_union()
    if position_re[0] != len(regex):
        raise RegexSyntaxError("Unbalanced ')'")
    return root



def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    ast = parse(regex)
    states = set()
    alphabet = set()
    transitions = {}
    next_id = [0]

    def new_state():
        s = next_id[0]
        next_id[0] += 1
        states.add(s)
        return s

    def add_edge(source, symbole, destination):
        if source not in transitions:
            transitions[source] = {}
        if symbole not in transitions[source]:
            transitions[source][symbole] = set()
        transitions[source][symbole].add(destination)
        if symbole != EPS:
            alphabet.add(symbole)

    def build(node: _Node):
        if node.kind == "literal":
            s = new_state()
            e = new_state()
            add_edge(s, node.value, e)
            return s, e

        elif node.kind == "class":
            s = new_state()
            e = new_state()
            if node.value == "digit":
                chars = "0123456789"
            elif node.value == "letter":
                chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            for chaar in chars:
                add_edge(s, chaar, e)
            return s, e

        elif node.kind == "concat":
            first_s, previ_e = build(node.children[0])
            for child in node.children[1:]:
                child_s, child_e = build(child)
                add_edge(previ_e, EPS, child_s)
                previ_e = child_e
            return first_s, previ_e

        elif node.kind == "union":
            s = new_state()
            e = new_state()
            for child in node.children:
                child_s, child_e = build(child)
                add_edge(s, EPS, child_s)
                add_edge(child_e, EPS, e)
            return s, e

        elif node.kind == "plus":
            child_s, child_e = build(node.children[0])
            e = new_state()
            add_edge(child_e, EPS, child_s)
            add_edge(child_e, EPS, e)
            return child_s, e


    start_state, accept_state = build(ast)
    return NFA(
        states=states,
        alphabet=alphabet,
        transitions=transitions,
        start=start_state,
        accepts={accept_state},)
