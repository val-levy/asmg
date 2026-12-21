
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class NodeStats:
    n: int = 0
    successes: int = 0
    reward_sum: float = 0.0


@dataclass
class ModelNode:
    id: str
    version: str

    # Capability
    domain: str = "none"
    capabilities: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    # Contracts
    input_schema: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)

    # Resources
    model_ref: str = "none"
    weights_bytes: int = 0
    quantization: str = "none"
    kv_bytes_per_token: int = 0
    load_seconds: float = 0.0
    tokens_per_second: float = 0.0

    stats: dict[str, NodeStats] = field(default_factory=dict)



class EdgeKind(Enum):
    # dst may be able to do a task that src cannot
    ESCALATES_TO = "escalates_to"


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: EdgeKind


class adaptiveSpecializedModelGraph:

    def __init__(self):
        self.graph: dict[str, ModelNode] = {}
        self.edges: set[Edge] = set()

    @staticmethod
    def _check_str(value, name: str):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be str, got {type(value).__name__}")
        if not value:
            raise ValueError(f"{name} must not be empty")

    @staticmethod
    def _check_kind(kind):
        if not isinstance(kind, EdgeKind):
            raise TypeError(f"kind must be EdgeKind, got {type(kind).__name__}")

    def pushASMG(self, node: ModelNode):
        if not isinstance(node, ModelNode):
            raise TypeError(f"node must be ModelNode, got {type(node).__name__}")
        self._check_str(node.id, "node.id")
        self._check_str(node.version, "node.version")
        if node.id in self.graph:
            raise ValueError(f"node {node.id!r} already exists")
        self.graph[node.id] = node

    def popASMG(self, id: str):
        self._check_str(id, "id")
        del self.graph[id]  # KeyError if unknown, before any edge is touched
        self.edges = {e for e in self.edges if id not in (e.src, e.dst)}

    def add_edge(self, src: str, dst: str, kind: EdgeKind):
        self._check_str(src, "src")
        self._check_str(dst, "dst")
        self._check_kind(kind)
        if src == dst:
            raise ValueError(f"self-loop on {src!r}: a node cannot escalate to itself")
        for node_id in (src, dst):
            if node_id not in self.graph:
                raise KeyError(node_id)
        self.edges.add(Edge(src, dst, kind))

    def remove_edge(self, src: str, dst: str, kind: EdgeKind):
        self._check_str(src, "src")
        self._check_str(dst, "dst")
        self._check_kind(kind)
        self.edges.remove(Edge(src, dst, kind))  # KeyError if absent
