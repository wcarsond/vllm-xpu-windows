"""DeepSeek V4.1 compressed-attention sharing from GGUF metadata."""

from dataclasses import dataclass
from operator import index


@dataclass(frozen=True)
class AttentionLayout:
    ratios: tuple[int, ...]
    kv_sources: tuple[int, ...]
    index_sources: tuple[int, ...]
    candidate_source: int | None
    candidate_top_k_blocks: int | None
    candidate_block_size: int | None

    @classmethod
    def from_reader(cls, reader) -> "AttentionLayout":
        fields = reader.fields
        prefix = "deepseek41."

        def value(name):
            return fields[prefix + name].contents()

        num_layers = index(value("block_count"))
        raw_ratios = value("attention.compress_ratios")
        if num_layers <= 0 or len(raw_ratios) < num_layers:
            raise ValueError("Invalid attention compression ratios")
        ratios = tuple(index(ratio) for ratio in raw_ratios[:num_layers])
        kv_layers = {index(layer) for layer in value("attention.kv_source_layers")}
        index_layers = {
            index(layer) for layer in value("attention.indexer.source_layers")
        }
        if any(layer < 0 or layer >= num_layers for layer in kv_layers | index_layers):
            raise ValueError("Attention source layer out of range")

        kv_sources = []
        index_sources = []
        last_kv = last_index = -1
        for layer, ratio in enumerate(ratios):
            if ratio not in (0, 1, 2):
                raise ValueError(f"Unsupported compression ratio at layer {layer}")
            is_kv = layer in kv_layers
            is_index = layer in index_layers
            if ratio == 0:
                if is_kv or is_index:
                    raise ValueError("Uncompressed layer cannot be an attention source")
                kv_sources.append(-1)
                index_sources.append(-1)
                continue
            if is_kv:
                last_kv = layer
            if is_index:
                last_index = layer
            if (
                last_kv < 0
                or last_index < last_kv
                or ratios[last_kv] != ratio
                or ratios[last_index] != ratio
            ):
                raise ValueError(f"Layer {layer} has no matching attention sources")
            kv_sources.append(last_kv)
            index_sources.append(last_index)

        candidate_name = prefix + "attention.indexer.candidate_source_layer"
        candidate = index(fields[candidate_name].contents()) if candidate_name in fields else -1
        candidate_top_k = candidate_block_size = None
        if candidate >= 0:
            candidate_top_k = index(value("attention.indexer.candidate_top_k_blocks"))
            candidate_block_size = index(value("attention.indexer.candidate_block_size"))
            if (
                candidate >= num_layers
                or index_sources[candidate] != candidate
                or candidate_top_k <= 0
                or candidate_block_size <= 0
            ):
                raise ValueError("Invalid candidate selection metadata")
            if any(
                index_sources[layer] == layer and ratios[layer] != ratios[candidate]
                for layer in range(candidate + 1, num_layers)
            ):
                raise ValueError("Candidate consumers have incompatible compression ratios")
        elif candidate != -1:
            raise ValueError("Invalid candidate source layer")
        return cls(
            ratios, tuple(kv_sources), tuple(index_sources),
            candidate if candidate >= 0 else None, candidate_top_k, candidate_block_size,
        )
