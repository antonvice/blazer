"""Regression tests for the response and repeatability gates. No GPU required."""
from tune import winner


def trial(seconds, answer="ok", n=32):
    return [dict(name=str(i), answer=answer, generated=n, prompt=i+1, seconds=seconds) for i in range(3)]


def choose(last):
    return winner(dict(standard=[trial(1), trial(1)], qkv=[trial(.75), last]))


assert choose(trial(.82)) == "qkv"
for bad in [trial(.95), trial(.72, "different"), trial(.72, n=31), trial(.8)[:-1]]:
    assert choose(bad) == "standard"
assert winner(dict(standard=[trial(1)]*2, ffn=[trial(.7)]*2, qkv=[trial(.6),trial(.8)])) == "ffn"
print("Kernel timing, repeatability and output checks passed")
