"""Bounded experimental lookup of previously observed expert paths."""

from collections import Counter, OrderedDict, deque
from operator import index
from threading import Lock


class ExpertFingerprint:
    def __init__(
        self, *, layers: int, experts: int, route_size: int,
        max_entries: int, history_per_path: int = 16,
    ):
        values = (layers, experts, route_size, max_entries, history_per_path)
        if any(isinstance(value, bool) for value in values):
            raise TypeError("Fingerprint limits must be integers")
        layers, experts, route_size, max_entries, history_per_path = map(index, values)
        if min(layers, experts, route_size, max_entries, history_per_path) <= 0:
            raise ValueError("Fingerprint limits must be positive")
        if route_size > experts:
            raise ValueError("Route size exceeds expert count")
        self.layers = layers
        self.experts = experts
        self.route_size = route_size
        self.max_entries = max_entries
        self.history_per_path = history_per_path
        self.entries = OrderedDict()
        self.lock = Lock()

    def _key(self, source_layer, active_experts, target_layer):
        if isinstance(source_layer, bool) or isinstance(target_layer, bool):
            raise TypeError("Layer indices must be integers")
        source_layer, target_layer = index(source_layer), index(target_layer)
        if not 0 <= source_layer < target_layer < self.layers:
            raise ValueError("Target must be a later layer")
        return (source_layer, self._route(active_experts)), target_layer

    def _route(self, expert_ids):
        route = []
        for expert in expert_ids:
            if isinstance(expert, bool):
                raise TypeError("Expert IDs must be integers")
            expert = index(expert)
            if not 0 <= expert < self.experts:
                raise ValueError("Expert ID out of range")
            route.append(expert)
        if len(route) != self.route_size or len(set(route)) != len(route):
            raise ValueError("Expected a complete route of unique experts")
        return tuple(sorted(route))

    def observe(self, source_layer, active_experts, target_layer, actual_experts):
        key, target_layer = self._key(source_layer, active_experts, target_layer)
        route = self._route(actual_experts)
        with self.lock:
            if key not in self.entries:
                if len(self.entries) == self.max_entries:
                    self.entries.popitem(last=False)
                self.entries[key] = {}
            paths = self.entries[key]
            self.entries.move_to_end(key)
            if target_layer not in paths:
                paths[target_layer] = deque(maxlen=self.history_per_path)
            paths[target_layer].append(route)

    def predict(self, source_layer, active_experts, target_layer, width):
        key, target_layer = self._key(source_layer, active_experts, target_layer)
        if isinstance(width, bool):
            raise TypeError("Prediction width must be an integer")
        width = index(width)
        if not 0 < width <= self.experts:
            raise ValueError("Prediction width out of range")
        with self.lock:
            chosen = key if target_layer in self.entries.get(key, {}) else None
            if chosen is None:
                best_overlap = 0
                active = set(key[1])
                for candidate, paths in reversed(self.entries.items()):
                    if candidate[0] != key[0] or target_layer not in paths:
                        continue
                    overlap = len(active.intersection(candidate[1]))
                    if overlap > best_overlap:
                        chosen, best_overlap = candidate, overlap
            if chosen is None:
                return []
            self.entries.move_to_end(chosen)
            counts = Counter(
                expert
                for route in reversed(self.entries[chosen][target_layer])
                for expert in route
            )
            return [expert for expert, _ in counts.most_common(width)]
