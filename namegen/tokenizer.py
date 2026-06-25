from collections import Counter

__all__ = ['CharTokenizer']

class CharTokenizer:
    def __init__(self, strings: list[str]):
        counts = Counter(''.join(strings))
        self.alphabet = '_' + ''.join(c for c, _ in counts.most_common())
        self._ctoi = {c: i for i, c in enumerate(self.alphabet)}
        self._itoc = {i: c for i, c in enumerate(self.alphabet)}

    def dict_size(self) -> int:
        return len(self.alphabet)

    def str_to_indices(self, s: str) -> list[int]:
        return [self._ctoi[c] for c in s]

    def indices_to_str(self, indices) -> str:
        return ''.join(self._itoc[i] for i in indices)
