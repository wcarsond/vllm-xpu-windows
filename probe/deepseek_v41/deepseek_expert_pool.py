"""Optional bounded per-layer host pool for routed expert projections."""

from threading import Lock


class ExpertPool:
    def __init__(self, pager, budget_bytes: int, layers: int):
        if isinstance(budget_bytes, bool) or budget_bytes <= 0 or layers <= 0:
            raise ValueError("Expert pool requires a positive budget and layer count")
        self.pager = pager
        self.layers = layers
        self.lock = Lock()
        self.entries = [{} for _ in range(layers)]
        self.selected = [set() for _ in range(layers)]
        sizes = []
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        for layer in range(layers):
            names = [f"blk.{layer}.ffn_{part}_exps.weight" for part in ("gate", "up", "down")]
            expert_bytes = sum(pager.tensors[name].data[0].nbytes for name in names)
            sizes.append(expert_bytes)
        slots = min(budget_bytes // max(sizes), 6 * layers)
        if not slots:
            raise ValueError("Expert pool budget cannot hold one expert")
        self.capacities = [
            (layer + 1) * slots // layers - layer * slots // layers
            for layer in range(layers)
        ]

    def prepare(self, layer: int, expert_ids: list[int]) -> None:
        if not 0 <= layer < self.layers:
            raise ValueError("Expert pool layer is out of range")
        with self.lock:
            entries = self.entries[layer]
            old = {expert for expert, _ in entries}
            ordered = list(dict.fromkeys(expert_ids))
            keep = [expert for expert in ordered if expert in old]
            keep.extend(expert for expert in ordered if expert not in old)
            selected = set(keep[:self.capacities[layer]])
            for key in list(entries):
                if key[0] not in selected:
                    self.bytes -= entries.pop(key).nbytes
            self.selected[layer] = selected

    def get(self, layer: int, name: str, expert_id: int):
        with self.lock:
            if expert_id not in self.selected[layer]:
                return None
            entries = self.entries[layer]
            key = (expert_id, name)
            packed = entries.get(key)
            if packed is None:
                self.misses += 1
                packed = self.pager.read_experts(name, [expert_id])
                entries[key] = packed
                self.bytes += packed.nbytes
            else:
                self.hits += 1
            return packed
