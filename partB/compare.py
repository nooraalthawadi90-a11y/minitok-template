import tiktoken

from minitok.automata import build_token_dfa, scan, ScanError
from minitok.spec import load_spec

with open("partB/corpus.txt", encoding="utf-8") as file:
    text = file.read()

spec = load_spec("partB/tokens.json")
dfa = build_token_dfa(spec)
try:
    part_a_tokens = scan(dfa, spec, text)
except ScanError as error:
    print("Unmatched character:", repr(text[error.position]))
    print("At position:", error.position)
    raise

encoding = tiktoken.get_encoding("cl100k_base")
tiktoken_ids = encoding.encode(text)

print("Part A token classes:", len(spec.tokens))
print("Part A corpus tokens:", len(part_a_tokens))
print("cl100k_base vocabulary size:", encoding.n_vocab)
print("tiktoken corpus tokens:", len(tiktoken_ids))
