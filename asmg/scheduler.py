"""Step ordering and the memory manager (plan-aware eviction, then GreedyDual-Size score)."""
CTX_TOKENS = 4096  # ponytail: fixed KV context estimate per loaded node


def node_bytes(n):
    return n.weights_bytes + n.kv_bytes_per_token * CTX_TOKENS


def pick_next(remaining, done, loaded, last, nodes):
    """Ready step: warm node first, then same node as last step, then lower load_seconds."""
    ready = [s for s in remaining if set(s.depends_on) <= done]
    if not ready:
        return None
    return min(ready, key=lambda s: (s.node not in loaded, s.node != last, nodes[s.node].load_seconds))


def order(steps, loaded, nodes):
    """Full order assuming nothing is evicted (for display/tests)."""
    rem, done, loaded, last, out = list(steps), set(), set(loaded), None, []
    while rem:
        s = pick_next(rem, done, loaded, last, nodes)
        rem.remove(s)
        done.add(s.id)
        loaded.add(s.node)
        last = s.node
        out.append(s)
    return out


class Memory:
    def __init__(self, budget, router_bytes=0):
        self.avail = budget - router_bytes  # router is pinned, subtracted up front
        self.loaded: dict[str, int] = {}  # node id -> last-used tick
        self.tick = 0

    def used(self, nodes):
        return sum(node_bytes(nodes[i]) for i in self.loaded)

    def reuse_prob(self, n):
        """Laplace-smoothed usage share, decayed by ticks since last use."""
        uses = sum(s.n for s in n.stats.values())
        age = self.tick - self.loaded[n.id]
        return (uses + 1) / (uses + 2) / (1 + age)

    def score(self, n):  # GreedyDual-Size style: cheap-to-reload, big, unlikely nodes go first
        return self.reuse_prob(n) * n.load_seconds / max(node_bytes(n), 1)

    def ensure(self, node, nodes, needed=()):
        """Load node (touch if warm). Evict only if needed: nodes outside `needed` first, lowest score;
        needed ones only if forced. Returns evicted ids. Raises MemoryError if it can never fit."""
        self.tick += 1
        if node.id in self.loaded:
            self.loaded[node.id] = self.tick
            return []
        if node_bytes(node) > self.avail:
            raise MemoryError(f"{node.id} needs {node_bytes(node)} bytes, budget is {self.avail}")
        evicted = []
        while self.used(nodes) + node_bytes(node) > self.avail:
            cands = sorted(self.loaded, key=lambda i: (i in needed, self.score(nodes[i])))
            evicted.append(cands[0])
            del self.loaded[cands[0]]
        self.loaded[node.id] = self.tick
        return evicted
