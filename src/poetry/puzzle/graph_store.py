from __future__ import annotations

import hashlib
import json

from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING

from poetry.core.version.markers import AnyMarker
from poetry.core.version.markers import EmptyMarker


if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator

    from packaging.utils import NormalizedName
    from poetry.core.packages.package import Package
    from poetry.core.version.markers import BaseMarker

    from poetry.packages.transitive_package_info import TransitivePackageInfo


def _package_key(package: Package) -> str:
    return (
        f"{package.name}:{package.version}"
        f":{package.source_type or ''}"
        f":{package.source_url or ''}"
        f":{package.source_reference or ''}"
        f":{package.source_resolved_reference or ''}"
        f":{package.source_subdirectory or ''}"
    )


def _marker_key(marker: BaseMarker) -> str:
    if isinstance(marker, type(AnyMarker())):
        return "*"
    if isinstance(marker, type(EmptyMarker())):
        return ""
    return str(marker)


@dataclass(frozen=True)
class GraphEdge:
    parent_key: str
    child_key: str
    groups: frozenset[NormalizedName]
    marker: str

    def to_dict(self) -> dict[str, object]:
        return {
            "parent": self.parent_key,
            "child": self.child_key,
            "groups": sorted(self.groups),
            "marker": self.marker,
        }


@dataclass(frozen=True)
class GraphNode:
    key: str
    name: NormalizedName
    version: str
    depth: int
    groups: frozenset[NormalizedName]
    markers: tuple[tuple[NormalizedName, str], ...]
    optional: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "name": self.name,
            "version": self.version,
            "depth": self.depth,
            "groups": sorted(self.groups),
            "markers": {g: m for g, m in self.markers},
            "optional": self.optional,
        }


@dataclass(frozen=True)
class GraphSnapshot:
    content_hash: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "content_hash": self.content_hash,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


class DependencyGraphStore:
    """Immutable, content-addressed store for dependency graph snapshots.

    Stores the result of each solver run as a frozen ``GraphSnapshot``
    keyed by a deterministic SHA-256 content hash.  Identical resolutions
    collapse to the same hash, enabling cheap equality checks and diff
    operations between successive solves without re-traversing the graph.
    Snapshots are never mutated once stored.
    """

    def __init__(self) -> None:
        self._snapshots: dict[str, GraphSnapshot] = {}

    @property
    def snapshot_count(self) -> int:
        return len(self._snapshots)

    def snapshot_keys(self) -> list[str]:
        return list(self._snapshots.keys())

    def store(
        self,
        solved_packages: dict[Package, TransitivePackageInfo],
        parent_edges: dict[str, list[tuple[str, frozenset[NormalizedName], str]]]
        | None = None,
    ) -> GraphSnapshot:
        nodes, edges = self._build_graph(solved_packages, parent_edges)
        content_hash = self._compute_hash(nodes, edges)

        if content_hash in self._snapshots:
            return self._snapshots[content_hash]

        snapshot = GraphSnapshot(
            content_hash=content_hash,
            nodes=tuple(nodes),
            edges=tuple(edges),
        )
        self._snapshots[content_hash] = snapshot
        return snapshot

    def get(self, content_hash: str) -> GraphSnapshot | None:
        return self._snapshots.get(content_hash)

    def contains(self, content_hash: str) -> bool:
        return content_hash in self._snapshots

    def view(self, content_hash: str) -> GraphView:
        snapshot = self._snapshots.get(content_hash)
        if snapshot is None:
            raise KeyError(f"No snapshot with hash {content_hash}")
        return GraphView(snapshot)

    def _build_graph(
        self,
        solved_packages: dict[Package, TransitivePackageInfo],
        parent_edges: dict[str, list[tuple[str, frozenset[NormalizedName], str]]]
        | None = None,
    ) -> tuple[list[GraphNode], list[GraphEdge]]:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []

        for package, info in sorted(
            solved_packages.items(), key=lambda x: _package_key(x[0])
        ):
            key = _package_key(package)
            marker_tuples = tuple(
                sorted(
                    (group, _marker_key(marker))
                    for group, marker in info.markers.items()
                )
            )
            node = GraphNode(
                key=key,
                name=package.name,
                version=str(package.version),
                depth=info.depth,
                groups=frozenset(info.groups),
                markers=marker_tuples,
                optional=package.optional,
            )
            nodes.append(node)

            if parent_edges and key in parent_edges:
                for parent_key, groups, marker_str in parent_edges[key]:
                    edges.append(
                        GraphEdge(
                            parent_key=parent_key,
                            child_key=key,
                            groups=groups,
                            marker=marker_str,
                        )
                    )
            else:
                for dep in package.requires:
                    for other_pkg in solved_packages:
                        if other_pkg.name == dep.name and other_pkg.satisfies(dep):
                            edges.append(
                                GraphEdge(
                                    parent_key=key,
                                    child_key=_package_key(other_pkg),
                                    groups=frozenset(dep.groups),
                                    marker=_marker_key(dep.marker),
                                )
                            )

        edges.sort(key=lambda e: (e.parent_key, e.child_key, sorted(e.groups), e.marker))
        return nodes, edges

    @staticmethod
    def _compute_hash(nodes: list[GraphNode], edges: list[GraphEdge]) -> str:
        canonical = json.dumps(
            {
                "nodes": [n.to_dict() for n in nodes],
                "edges": [e.to_dict() for e in edges],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class GraphView:
    """Read-only, indexed view into a ``GraphSnapshot``.

    Provides O(1) lookups by package key or name, parent/child edge
    traversal, and a ``diff`` method that computes the set of added,
    removed, and changed packages between two views.  Used by
    ``ResolutionSession`` to let callers inspect and compare solver
    results without touching the underlying frozen snapshot data.
    """

    def __init__(self, snapshot: GraphSnapshot) -> None:
        self._snapshot = snapshot
        self._nodes_by_key: dict[str, GraphNode] = {n.key: n for n in snapshot.nodes}
        self._nodes_by_name: dict[NormalizedName, list[GraphNode]] = {}
        for node in snapshot.nodes:
            self._nodes_by_name.setdefault(node.name, []).append(node)
        self._children: dict[str, list[GraphEdge]] = {}
        self._parents: dict[str, list[GraphEdge]] = {}
        for edge in snapshot.edges:
            self._children.setdefault(edge.parent_key, []).append(edge)
            self._parents.setdefault(edge.child_key, []).append(edge)

    @property
    def content_hash(self) -> str:
        return self._snapshot.content_hash

    @property
    def snapshot(self) -> GraphSnapshot:
        return self._snapshot

    @property
    def node_count(self) -> int:
        return len(self._snapshot.nodes)

    @property
    def edge_count(self) -> int:
        return len(self._snapshot.edges)

    def nodes(self) -> Iterator[GraphNode]:
        return iter(self._snapshot.nodes)

    def edges(self) -> Iterator[GraphEdge]:
        return iter(self._snapshot.edges)

    def get_node(self, key: str) -> GraphNode | None:
        return self._nodes_by_key.get(key)

    def get_nodes_by_name(self, name: NormalizedName) -> list[GraphNode]:
        return self._nodes_by_name.get(name, [])

    def children_of(self, key: str) -> list[GraphEdge]:
        return self._children.get(key, [])

    def parents_of(self, key: str) -> list[GraphEdge]:
        return self._parents.get(key, [])

    def has_node(self, name: NormalizedName) -> bool:
        return name in self._nodes_by_name

    def package_names(self) -> frozenset[NormalizedName]:
        return frozenset(self._nodes_by_name.keys())

    def diff(self, other: GraphView) -> GraphDiff:
        """Compute the difference between this view and another."""
        self_names = self.package_names()
        other_names = other.package_names()

        added = other_names - self_names
        removed = self_names - other_names
        common = self_names & other_names

        changed: set[NormalizedName] = set()
        for name in common:
            self_nodes = self.get_nodes_by_name(name)
            other_nodes = other.get_nodes_by_name(name)
            self_keys = {n.key for n in self_nodes}
            other_keys = {n.key for n in other_nodes}
            if self_keys != other_keys:
                changed.add(name)
            else:
                for sn in self_nodes:
                    on = other.get_node(sn.key)
                    if on is None or sn != on:
                        changed.add(name)
                        break

        return GraphDiff(
            added=frozenset(added),
            removed=frozenset(removed),
            changed=frozenset(changed),
            unchanged=frozenset(common - changed),
        )


@dataclass(frozen=True)
class GraphDiff:
    added: frozenset[NormalizedName]
    removed: frozenset[NormalizedName]
    changed: frozenset[NormalizedName]
    unchanged: frozenset[NormalizedName]

    @property
    def is_empty(self) -> bool:
        return not self.added and not self.removed and not self.changed
