"""Explicit offline plumbing doubles, never evidence of model retrieval quality."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CodepointTokenizer:
    """One token per Unicode codepoint, plus two distinct special tokens."""

    repository: str = "wikivector/test-codepoints"
    revision: str = "1" * 40
    model_max_length: int = 512

    def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
        ids = tuple(ord(character) + 3 for character in text)
        return (1, *ids, 2) if add_special_tokens else ids

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
        return tuple((index, index + 1) for index in range(len(text)))


@dataclass(frozen=True)
class BoundaryTokenizer(CodepointTokenizer):
    """Merge ``ab`` across concatenated parts to expose nonadditive counts."""

    repository: str = "wikivector/test-boundaries"
    revision: str = "2" * 40

    def offsets(self, text: str) -> tuple[tuple[int, int], ...]:
        spans = []
        index = 0
        while index < len(text):
            end = index + (2 if text.startswith("ab", index) else 1)
            spans.append((index, end))
            index = end
        return tuple(spans)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> tuple[int, ...]:
        ids = tuple(
            1_200_000 if end - start == 2 else ord(text[start]) + 3
            for start, end in self.offsets(text)
        )
        return (1, *ids, 2) if add_special_tokens else ids
