"""DeepSeek V4.1 Engram hashes using the GGUF's absolute table offsets."""

from operator import index
from typing import Sequence


class EngramHash:
    def __init__(self, reader) -> None:
        def field(name):
            return reader.fields[f"deepseek41.{name}"].contents()

        self.layer_ids = tuple(field("ple.layers"))
        self.ngram_size = field("ple.ngram_size")
        self.heads = field("ple.heads_per_ngram")
        self.multipliers = tuple(field("ple.layer_multipliers"))
        self.offsets = tuple(field("ple.head_offsets"))
        self.primes = tuple(field("ple.head_vocab_sizes"))
        self.token_map = tuple(field("engram.token_map"))
        pad_token = field("engram.pad_token_id")
        if (
            not self.layer_ids
            or len(set(self.layer_ids)) != len(self.layer_ids)
            or self.ngram_size < 2
            or self.heads <= 0
            or not 0 <= pad_token < len(self.token_map)
            or self.token_map[pad_token] < 0
        ):
            raise ValueError("Invalid Engram hash metadata")
        self.pad = self.token_map[pad_token]
        self.columns = (self.ngram_size - 1) * self.heads
        if (
            len(self.multipliers) != len(self.layer_ids) * self.ngram_size
            or len(self.offsets) != len(self.layer_ids) * self.columns
            or len(self.primes) != len(self.offsets)
        ):
            raise ValueError("Invalid Engram hash metadata dimensions")
        rows = next(
            tensor.data.shape[0]
            for tensor in reader.tensors
            if tensor.name == "per_layer_token_embd.weight"
        )
        end = 0
        for offset, prime in zip(self.offsets, self.primes):
            if prime <= 0 or offset < end or offset + prime > rows:
                raise ValueError("Invalid Engram hash bucket range")
            end = offset + prime

    def hash_token(
        self, token: int, previous: Sequence[int], layer_id: int
    ) -> list[int]:
        """Return absolute rows for one token; previous is oldest to newest."""
        try:
            layer = self.layer_ids.index(layer_id)
        except ValueError as exc:
            raise ValueError(f"No Engram layer {layer_id}") from exc

        def compressed(token_id):
            token_id = index(token_id)
            return self.token_map[token_id] if 0 <= token_id < len(self.token_map) else -1

        current = compressed(token)
        blocked = current < 0
        mask = (1 << 64) - 1
        rolling = (
            (self.pad if blocked else current) * self.multipliers[layer * self.ngram_size]
        ) & mask
        result = []
        for shift in range(1, self.ngram_size):
            value = compressed(previous[-shift]) if shift <= len(previous) else -1
            blocked = blocked or value < 0
            rolling ^= (
                (self.pad if blocked else value)
                * self.multipliers[layer * self.ngram_size + shift]
            ) & mask
            for head in range(self.heads):
                column = layer * self.columns + (shift - 1) * self.heads + head
                result.append(rolling % self.primes[column] + self.offsets[column])
        return result
