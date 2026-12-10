"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for charr in s:
            next_state= set()
            for state in current:
                if state in self.transitions:
                    if charr in self.transitions[state]:
                        for nextt in self.transitions[state][charr]:
                            next_state.add(nextt)
            current = eps_closure(self, next_state)
        
        for state in current:
            if state in self.accepts:
                return True
        return False


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        current = self.start

        for char in s:
            if current not in self.transitions:
                return None

            transitions = self.transitions[current]
            if char not in transitions:
                return None

            current = transitions[char]

        return self.accepts.get(current)




@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    set_closure = set(states)
    list_stack = list(states)
    while(len(list_stack) > 0):
        current = list_stack.pop()
        if current in nfa.transitions:
            if EPS in nfa.transitions[current]:
                for nexxt in nfa.transitions[current][EPS]:
                    if nexxt not in set_closure:
                        set_closure.add(nexxt)
                        list_stack.append(nexxt)
    return set_closure



def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).
    """
    start_subset = frozenset(eps_closure(nfa, {nfa.start}))
    subset_ids = {start_subset: 0}
    pending = [start_subset]
    transitions = {}
    accepts = {}

    while pending:
        subset = pending.pop()
        state_id = subset_ids[subset]
        transitions[state_id] = {}

        for char in nfa.alphabet:
            next_state = set()
            for state in subset:
                destinations = nfa.transitions.get(state, {}).get(char, set())
                next_state.update(destinations)
            # The empty subset is used as the dead state for missig moves
            destination_subset = frozenset(eps_closure(nfa, next_state))
            if destination_subset not in subset_ids:
                subset_ids[destination_subset] = len(subset_ids)
                pending.append(destination_subset)
            transitions[state_id][char] =subset_ids[destination_subset]

    for subset, dfa_id in subset_ids.items():
        candidates = []
        for nfa_state in subset:
            if nfa_state in label_of:
                candidates.append(label_of[nfa_state])
        for p in priority:
            if p in candidates:
                accepts[dfa_id] = p
                break

    return DFA(
        states=set(subset_ids.values()),
        alphabet=nfa.alphabet,
        transitions=transitions,
        start=subset_ids[start_subset],
        accepts=accepts
    )



def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex

    combined_nfa = NFA(
        states={0},
        alphabet=set(),
        transitions={0: {EPS: set()}},
        start=0,
        accepts=set()
    )

    label_of = {}
    priority = spec.names
    unused_id = 1

    for t in spec.tokens:
        result = compile_regex(t.regex)
        state_map = {}
        for state in result.states:
            state_map[state] = unused_id
            unused_id += 1
            combined_nfa.states.add(state_map[state])

        for source, edges in result.transitions.items():
            new_source = state_map[source]
            combined_nfa.transitions[new_source] = {}
            for symbol, destination in edges.items():
                new_destination_states = {state_map[d] for d in destination}
                combined_nfa.transitions[new_source][symbol] = new_destination_states
                if symbol != EPS:
                    combined_nfa.alphabet.add(symbol)

        combined_nfa.transitions[0][EPS].add(state_map[result.start])
        for state in result.accepts:
            combined_nfa.accepts.add(state_map[state])
            label_of[state_map[state]] = t.name

    return determinize(combined_nfa, label_of, priority)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    token_list = []
    position = 0
    skipped = set()

    for token in spec.tokens:
        if token.skip:
            skipped.add(token.name)

    while position < len(text):
        token_start = position
        current = dfa.start
        cursor = position
        last_label = None
        last_end = None

        while cursor < len(text):
            transition = dfa.transitions[current]
            if text[cursor] in transition:
                current = transition[text[cursor]]
                cursor += 1

                if current in dfa.accepts:
                    last_label = dfa.accepts[current]
                    last_end = cursor
            else:
                break

        if last_label is None:
            raise ScanError("No token match", token_start)
        else:
            if last_label not in skipped:
                token_list.append(
                    Token(last_label, text[token_start:last_end], token_start)
                )
            position = last_end

    return token_list

