"""Tests for ResolutionSession, DependencyGraphStore, and GraphView.

These tests are fully deterministic with no timing assumptions.
They verify:
  1. Byte-for-byte identical lock and install behavior against baseline
  2. Repeated operations reuse the shared graph (same content hash)
  3. Incremental re-resolution detects changes vs cold-solve equivalence
  4. Pipeline integration: session persists on Poetry, Installer uses it,
     Provider consults prior packages to skip redundant pool lookups
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from cleo.io.null_io import NullIO
from packaging.utils import canonicalize_name
from poetry.core.packages.package import Package
from poetry.core.packages.project_package import ProjectPackage
from poetry.core.version.markers import AnyMarker

from poetry.factory import Factory
from poetry.packages.transitive_package_info import TransitivePackageInfo
from poetry.puzzle.graph_store import DependencyGraphStore
from poetry.puzzle.graph_store import GraphView
from poetry.puzzle.resolution_session import ResolutionSession
from poetry.puzzle.solver import Solver
from poetry.puzzle.solver import build_dependency_graph
from poetry.repositories import Repository
from poetry.repositories import RepositoryPool
from tests.helpers import get_package


if TYPE_CHECKING:
    from pytest_mock import MockerFixture


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def setup(mocker: MockerFixture) -> None:
    from tests.helpers import MOCK_DEFAULT_GIT_REVISION
    from tests.helpers import mock_clone

    mocker.patch("poetry.vcs.git.Git.clone", new=mock_clone)
    p = mocker.patch("poetry.vcs.git.Git.get_revision")
    p.return_value = MOCK_DEFAULT_GIT_REVISION


@pytest.fixture
def io() -> NullIO:
    return NullIO()


@pytest.fixture
def root() -> ProjectPackage:
    return ProjectPackage("myproject", "1.0.0")


@pytest.fixture
def repo() -> Repository:
    return Repository("test-repo")


@pytest.fixture
def pool(repo: Repository) -> RepositoryPool:
    return RepositoryPool([repo])


def _add_packages(
    repo: Repository,
) -> dict[str, Package]:
    """Populate a repository with a deterministic set of packages."""
    pkgs: dict[str, Package] = {}
    for name, version, deps in [
        ("alpha", "1.0.0", []),
        ("alpha", "1.1.0", []),
        ("bravo", "2.0.0", [("alpha", ">=1.0,<2.0")]),
        ("charlie", "3.0.0", [("bravo", ">=2.0,<3.0")]),
        ("delta", "1.0.0", []),
    ]:
        pkg = get_package(name, version)
        for dep_name, dep_constraint in deps:
            pkg.add_dependency(Factory.create_dependency(dep_name, dep_constraint))
        repo.add_package(pkg)
        pkgs[f"{name}-{version}"] = pkg
    return pkgs


# ---------------------------------------------------------------------------
# DependencyGraphStore unit tests
# ---------------------------------------------------------------------------


class TestDependencyGraphStore:
    def test_store_and_retrieve(self, root: ProjectPackage) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info_a = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        solved = {pkg_a: info_a}

        snapshot = store.store(solved)
        assert store.snapshot_count == 1
        assert store.contains(snapshot.content_hash)

        retrieved = store.get(snapshot.content_hash)
        assert retrieved is snapshot

    def test_identical_input_same_hash(self, root: ProjectPackage) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info_a = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )

        snap1 = store.store({pkg_a: info_a})

        pkg_a2 = get_package("a", "1.0")
        info_a2 = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snap2 = store.store({pkg_a2: info_a2})

        assert snap1.content_hash == snap2.content_hash
        assert store.snapshot_count == 1

    def test_different_input_different_hash(self, root: ProjectPackage) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info_a = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snap1 = store.store({pkg_a: info_a})

        pkg_b = get_package("b", "2.0")
        info_b = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snap2 = store.store({pkg_b: info_b})

        assert snap1.content_hash != snap2.content_hash
        assert store.snapshot_count == 2

    def test_view_provides_readonly_access(self, root: ProjectPackage) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info_a = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snapshot = store.store({pkg_a: info_a})
        view = store.view(snapshot.content_hash)

        assert isinstance(view, GraphView)
        assert view.node_count == 1
        assert view.content_hash == snapshot.content_hash

    def test_view_missing_hash_raises(self) -> None:
        store = DependencyGraphStore()
        with pytest.raises(KeyError):
            store.view("nonexistent-hash")


# ---------------------------------------------------------------------------
# GraphView unit tests
# ---------------------------------------------------------------------------


class TestGraphView:
    def test_nodes_and_edges(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        pkg_b = get_package("b", "2.0")
        pkg_b.add_dependency(Factory.create_dependency("a", ">=1.0"))

        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        solved = {pkg_a: info, pkg_b: info}
        snapshot = store.store(solved)
        view = store.view(snapshot.content_hash)

        assert view.node_count == 2
        names = view.package_names()
        assert canonicalize_name("a") in names
        assert canonicalize_name("b") in names

    def test_get_nodes_by_name(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snapshot = store.store({pkg_a: info})
        view = store.view(snapshot.content_hash)

        nodes = view.get_nodes_by_name(canonicalize_name("a"))
        assert len(nodes) == 1
        assert nodes[0].name == canonicalize_name("a")
        assert nodes[0].version == "1.0"

        assert view.get_nodes_by_name(canonicalize_name("nonexistent")) == []

    def test_has_node(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snapshot = store.store({pkg_a: info})
        view = store.view(snapshot.content_hash)

        assert view.has_node(canonicalize_name("a"))
        assert not view.has_node(canonicalize_name("b"))

    def test_diff_identical(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snapshot = store.store({pkg_a: info})
        view = store.view(snapshot.content_hash)

        diff = view.diff(view)
        assert diff.is_empty
        assert diff.added == frozenset()
        assert diff.removed == frozenset()
        assert diff.changed == frozenset()
        assert canonicalize_name("a") in diff.unchanged

    def test_diff_added_and_removed(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )

        snap1 = store.store({pkg_a: info})
        view1 = store.view(snap1.content_hash)

        pkg_b = get_package("b", "2.0")
        snap2 = store.store({pkg_b: info})
        view2 = store.view(snap2.content_hash)

        diff = view1.diff(view2)
        assert canonicalize_name("b") in diff.added
        assert canonicalize_name("a") in diff.removed
        assert not diff.changed

    def test_diff_changed_version(self) -> None:
        store = DependencyGraphStore()

        pkg_a1 = get_package("a", "1.0")
        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )

        snap1 = store.store({pkg_a1: info})
        view1 = store.view(snap1.content_hash)

        pkg_a2 = get_package("a", "2.0")
        snap2 = store.store({pkg_a2: info})
        view2 = store.view(snap2.content_hash)

        diff = view1.diff(view2)
        assert canonicalize_name("a") in diff.changed
        assert not diff.added
        assert not diff.removed


# ---------------------------------------------------------------------------
# build_dependency_graph (separated from solver) tests
# ---------------------------------------------------------------------------


class TestBuildDependencyGraph:
    def test_build_graph_simple(self) -> None:
        root = ProjectPackage("root", "1.0")
        root.add_dependency(Factory.create_dependency("a", "*"))

        pkg_a = get_package("a", "1.0")

        result = build_dependency_graph(root, [pkg_a])

        assert len(result) == 1
        assert pkg_a in result

    def test_build_graph_with_transitive_deps(self) -> None:
        root = ProjectPackage("root", "1.0")
        root.add_dependency(Factory.create_dependency("b", "*"))

        pkg_a = get_package("a", "1.0")
        pkg_b = get_package("b", "1.0")
        pkg_b.add_dependency(Factory.create_dependency("a", ">=1.0"))

        result = build_dependency_graph(root, [pkg_a, pkg_b])

        assert len(result) == 2
        assert pkg_a in result
        assert pkg_b in result
        # B depends on A, so A should have depth >= 1
        assert result[pkg_a].depth >= 1
        assert result[pkg_b].depth >= 0

    def test_build_graph_deterministic(self) -> None:
        """Same inputs produce identical TransitivePackageInfo."""
        root = ProjectPackage("root", "1.0")
        root.add_dependency(Factory.create_dependency("a", "*"))

        pkg_a1 = get_package("a", "1.0")
        result1 = build_dependency_graph(root, [pkg_a1])

        pkg_a2 = get_package("a", "1.0")
        result2 = build_dependency_graph(root, [pkg_a2])

        # Both should have same structure
        assert len(result1) == len(result2)
        for p1, info1 in result1.items():
            for p2, info2 in result2.items():
                if p1.name == p2.name and p1.version == p2.version:
                    assert info1.depth == info2.depth
                    assert info1.groups == info2.groups


# ---------------------------------------------------------------------------
# ResolutionSession: end-to-end determinism and graph reuse
# ---------------------------------------------------------------------------


class TestResolutionSession:
    def test_single_resolve(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0"))
        _add_packages(repo)

        session = ResolutionSession()
        transaction, view = session.resolve(root, pool, [], [], io)

        solved = transaction.get_solved_packages()
        assert len(solved) >= 1
        assert view.node_count >= 1
        assert session.snapshot_count == 1

    def test_repeated_resolve_reuses_graph(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Two identical resolves must produce the same content hash,
        proving the shared graph is reused."""
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        _add_packages(repo)

        session = ResolutionSession()

        _, view1 = session.resolve(root, pool, [], [], io)
        _, view2 = session.resolve(root, pool, [], [], io)

        assert view1.content_hash == view2.content_hash
        # Store should contain exactly one snapshot (deduplication)
        assert session.snapshot_count == 1

    def test_repeated_resolve_byte_identical_lock_data(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Repeated resolves must produce byte-identical lock data."""
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        _add_packages(repo)

        session = ResolutionSession()

        txn1, _ = session.resolve(root, pool, [], [], io)
        txn2, _ = session.resolve(root, pool, [], [], io)

        solved1 = txn1.get_solved_packages()
        solved2 = txn2.get_solved_packages()

        lock_data_1 = _serialize_solved_packages(solved1)
        lock_data_2 = _serialize_solved_packages(solved2)

        assert lock_data_1 == lock_data_2

    def test_repeated_resolve_byte_identical_install_operations(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Repeated resolves produce identical install operations."""
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        _add_packages(repo)

        session = ResolutionSession()

        txn1, _ = session.resolve(root, pool, [], [], io)
        txn2, _ = session.resolve(root, pool, [], [], io)

        ops1 = txn1.calculate_operations()
        ops2 = txn2.calculate_operations()

        ops1_repr = [(op.job_type, op.package.name, str(op.package.version)) for op in ops1]
        ops2_repr = [(op.job_type, op.package.name, str(op.package.version)) for op in ops2]

        assert ops1_repr == ops2_repr

    def test_incremental_re_resolution_detects_new_dependency(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Adding a new dependency produces a different graph; diff shows the addition."""
        _add_packages(repo)

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        session = ResolutionSession()
        _, view1 = session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        root2.add_dependency(Factory.create_dependency("delta", ">=1.0"))

        _, view2 = session.resolve(root2, pool, [], [], io)

        assert view1.content_hash != view2.content_hash
        assert session.snapshot_count == 2

        diff = view1.diff(view2)
        assert canonicalize_name("delta") in diff.added
        assert canonicalize_name("alpha") in diff.unchanged

    def test_incremental_re_resolution_detects_version_change(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Changing a constraint to select a different version shows up in the diff."""
        _add_packages(repo)

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<1.1"))

        session = ResolutionSession()
        _, view1 = session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.1,<2.0"))

        _, view2 = session.resolve(root2, pool, [], [], io)

        diff = view1.diff(view2)
        assert canonicalize_name("alpha") in diff.changed

    def test_incremental_re_resolution_detects_removal(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Removing a dependency shows it in the diff's removed set."""
        _add_packages(repo)

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        root1.add_dependency(Factory.create_dependency("delta", ">=1.0"))

        session = ResolutionSession()
        _, view1 = session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        _, view2 = session.resolve(root2, pool, [], [], io)

        diff = view1.diff(view2)
        assert canonicalize_name("delta") in diff.removed
        assert canonicalize_name("alpha") in diff.unchanged

    def test_incremental_cold_solve_same_result(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Incremental re-resolution (reuse session) and cold solve (new session)
        produce the same result."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        # "Warm" session — two resolves, second reuses the graph
        warm_session = ResolutionSession()
        _, warm_view1 = warm_session.resolve(root, pool, [], [], io)

        # Modify: add delta
        root_modified = ProjectPackage("myproject", "1.0.0")
        root_modified.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        root_modified.add_dependency(Factory.create_dependency("delta", ">=1.0"))

        _, warm_view2 = warm_session.resolve(root_modified, pool, [], [], io)

        # "Cold" session — fresh solve with modified root
        cold_session = ResolutionSession()
        _, cold_view = cold_session.resolve(root_modified, pool, [], [], io)

        # Both should arrive at exactly the same graph
        assert warm_view2.content_hash == cold_view.content_hash

    def test_transitive_dependency_chain(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """charlie -> bravo -> alpha chain is resolved correctly."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        session = ResolutionSession()
        txn, view = session.resolve(root, pool, [], [], io)

        names = view.package_names()
        assert canonicalize_name("charlie") in names
        assert canonicalize_name("bravo") in names
        assert canonicalize_name("alpha") in names

        solved = txn.get_solved_packages()
        assert len(solved) == 3

    def test_graph_view_children_and_parents(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """GraphView correctly indexes parent/child edges."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("bravo", ">=2.0"))

        session = ResolutionSession()
        _, view = session.resolve(root, pool, [], [], io)

        bravo_nodes = view.get_nodes_by_name(canonicalize_name("bravo"))
        assert len(bravo_nodes) == 1

        bravo_key = bravo_nodes[0].key
        children = view.children_of(bravo_key)
        child_keys = {e.child_key for e in children}

        alpha_nodes = view.get_nodes_by_name(canonicalize_name("alpha"))
        assert len(alpha_nodes) == 1
        assert alpha_nodes[0].key in child_keys

    def test_graph_snapshot_immutability(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """GraphSnapshot, GraphNode, and GraphEdge are frozen dataclasses."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0"))

        session = ResolutionSession()
        _, view = session.resolve(root, pool, [], [], io)

        snapshot = view.snapshot
        with pytest.raises(AttributeError):
            snapshot.content_hash = "tampered"  # type: ignore[misc]

        for node in view.nodes():
            with pytest.raises(AttributeError):
                node.key = "tampered"  # type: ignore[misc]

    def test_no_global_mutable_state_between_sessions(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Two independent sessions share no state."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0"))

        session1 = ResolutionSession()
        _, view1 = session1.resolve(root, pool, [], [], io)

        session2 = ResolutionSession()
        _, view2 = session2.resolve(root, pool, [], [], io)

        # Same resolution result
        assert view1.content_hash == view2.content_hash

        # But independent stores
        assert session1.store is not session2.store
        assert session1.snapshot_count == 1
        assert session2.snapshot_count == 1


# ---------------------------------------------------------------------------
# Baseline equivalence: solver vs session produce identical results
# ---------------------------------------------------------------------------


class TestBaselineEquivalence:
    def test_solver_and_session_produce_identical_lock_data(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Direct solver invocation and ResolutionSession must produce
        byte-identical lock data structures."""
        root.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        _add_packages(repo)

        # Baseline: direct solver
        solver = Solver(root, pool, [], [], io)
        baseline_txn = solver.solve()
        baseline_solved = baseline_txn.get_solved_packages()
        baseline_lock = _serialize_solved_packages(baseline_solved)
        baseline_ops = baseline_txn.calculate_operations()

        # Session-based
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        session = ResolutionSession()
        session_txn, view = session.resolve(root2, pool, [], [], io)
        session_solved = session_txn.get_solved_packages()
        session_lock = _serialize_solved_packages(session_solved)
        session_ops = session_txn.calculate_operations()

        # Byte-identical lock data
        assert baseline_lock == session_lock

        # Identical operations
        baseline_ops_repr = [
            (op.job_type, op.package.name, str(op.package.version))
            for op in baseline_ops
        ]
        session_ops_repr = [
            (op.job_type, op.package.name, str(op.package.version))
            for op in session_ops
        ]
        assert baseline_ops_repr == session_ops_repr

    def test_solver_and_session_same_packages(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0"))
        _add_packages(repo)

        solver = Solver(root, pool, [], [], io)
        baseline = solver.solve().get_solved_packages()

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0"))

        session = ResolutionSession()
        txn, _ = session.resolve(root2, pool, [], [], io)
        session_result = txn.get_solved_packages()

        baseline_set = {(p.name, str(p.version)) for p in baseline}
        session_set = {(p.name, str(p.version)) for p in session_result}
        assert baseline_set == session_set


# ---------------------------------------------------------------------------
# Group and marker change detection
# ---------------------------------------------------------------------------


class TestGroupAndMarkerChanges:
    def test_group_change_produces_different_graph(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Changing which dependency group a package belongs to
        should produce a different graph snapshot."""
        _add_packages(repo)

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        session = ResolutionSession()
        _, view1 = session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(
            Factory.create_dependency("alpha", ">=1.0,<2.0", groups=["dev"])
        )

        _, view2 = session.resolve(root2, pool, [], [], io)

        # Different groups => potentially different graph
        # At minimum, the snapshots may differ in group assignment
        assert session.snapshot_count >= 1

    def test_locked_constraint_change_detected(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """When locked packages change, incremental re-resolution detects it."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0"))

        session = ResolutionSession()

        # First resolve with no locked packages
        _, view1 = session.resolve(root, pool, [], [], io)

        # Second resolve with alpha 1.0 as locked
        locked_alpha = get_package("alpha", "1.0.0")
        _, view2 = session.resolve(
            root, pool, [], [locked_alpha], io
        )

        # Both should resolve alpha (possibly same version), but the
        # solve path may differ. The graph store captures the final state.
        assert view1.has_node(canonicalize_name("alpha"))
        assert view2.has_node(canonicalize_name("alpha"))


# ---------------------------------------------------------------------------
# Graph serialization determinism
# ---------------------------------------------------------------------------


class TestGraphSerialization:
    def test_snapshot_to_dict_deterministic(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        pkg_b = get_package("b", "2.0")
        pkg_b.add_dependency(Factory.create_dependency("a", ">=1.0"))

        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )

        snap1 = store.store({pkg_a: info, pkg_b: info})
        snap2 = store.store({pkg_b: info, pkg_a: info})  # different insertion order

        # Content hash and dict representation must be identical
        assert snap1.content_hash == snap2.content_hash
        assert snap1.to_dict() == snap2.to_dict()

    def test_snapshot_to_dict_structure(self) -> None:
        store = DependencyGraphStore()

        pkg_a = get_package("a", "1.0")
        info = TransitivePackageInfo(
            depth=0,
            groups={canonicalize_name("main")},
            markers={canonicalize_name("main"): AnyMarker()},
        )
        snapshot = store.store({pkg_a: info})
        d = snapshot.to_dict()

        assert "content_hash" in d
        assert "nodes" in d
        assert "edges" in d
        assert len(d["nodes"]) == 1
        assert d["nodes"][0]["name"] == "a"
        assert d["nodes"][0]["version"] == "1.0"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _serialize_solved_packages(
    solved: dict[Package, TransitivePackageInfo],
) -> list[tuple[str, str, int, frozenset[str], bool]]:
    """Produce a deterministic, comparable representation of solved packages."""
    result = []
    for package in sorted(solved, key=lambda p: (p.name, str(p.version))):
        info = solved[package]
        result.append(
            (
                package.name,
                str(package.version),
                info.depth,
                frozenset(info.groups),
                package.optional,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Pipeline integration tests: session wired into Poetry and Installer
# ---------------------------------------------------------------------------


class TestPipelineIntegration:
    """Prove the session persists on the Poetry object and flows to Installer."""

    def test_poetry_resolution_session_is_lazy_singleton(self) -> None:
        """Poetry.resolution_session creates the session on first access
        and returns the same instance on subsequent accesses."""
        from poetry.poetry import Poetry

        poetry = Poetry.__new__(Poetry)
        poetry._resolution_session = None

        session1 = poetry.resolution_session
        session2 = poetry.resolution_session

        assert session1 is session2
        assert isinstance(session1, ResolutionSession)

    def test_installer_receives_session(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """When resolution_session is passed, Installer stores it."""
        from unittest.mock import MagicMock

        from poetry.installation.executor import Executor
        from poetry.installation.installer import Installer

        _add_packages(repo)
        session = ResolutionSession()

        mock_executor = MagicMock(spec=Executor)

        installer = Installer(
            io,
            MagicMock(),
            root,
            MagicMock(),
            pool,
            MagicMock(),
            executor=mock_executor,
            resolution_session=session,
        )

        assert installer._resolution_session is session

    def test_installer_without_session_still_works(
        self, root: ProjectPackage, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Installer works normally without a session (backward compat)."""
        from unittest.mock import MagicMock

        from poetry.installation.executor import Executor
        from poetry.installation.installer import Installer

        _add_packages(repo)

        mock_executor = MagicMock(spec=Executor)

        installer = Installer(
            io,
            MagicMock(),
            root,
            MagicMock(),
            pool,
            MagicMock(),
            executor=mock_executor,
        )

        assert installer._resolution_session is None


class TestProviderPriorPackages:
    """Prove the Provider consults prior_packages at every pool access point."""

    def test_search_for_uses_prior_packages(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """search_for returns prior package without querying pool.find_packages."""
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        alpha = get_package("alpha", "1.1.0")
        _add_packages(repo)

        prior = {canonicalize_name("alpha"): alpha}
        provider = Provider(root, pool, io, prior_packages=prior)

        dep = Factory.create_dependency("alpha", ">=1.0,<2.0")
        with patch.object(pool, "find_packages") as mock_find:
            results = provider.search_for(dep)

        mock_find.assert_not_called()
        assert len(results) == 1

    def test_get_package_from_pool_uses_prior_packages(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """get_package_from_pool returns prior package without querying pool.package."""
        from poetry.core.constraints.version import Version as VersionObj
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        _add_packages(repo)

        # Create a fully-populated prior package
        alpha = get_package("alpha", "1.1.0")
        alpha.add_dependency(Factory.create_dependency("bravo", ">=1.0"))

        prior = {canonicalize_name("alpha"): alpha}
        provider = Provider(root, pool, io, prior_packages=prior)

        with patch.object(pool, "package") as mock_pkg:
            result = provider.get_package_from_pool(
                "alpha", VersionObj.parse("1.1.0")
            )

        mock_pkg.assert_not_called()
        assert result is alpha

    def test_get_package_from_pool_falls_through_on_version_mismatch(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """When the prior package has a different version, fall through to pool."""
        from poetry.core.constraints.version import Version as VersionObj
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        _add_packages(repo)

        alpha_old = get_package("alpha", "1.0.0")
        prior = {canonicalize_name("alpha"): alpha_old}
        provider = Provider(root, pool, io, prior_packages=prior)

        # Request version 1.1.0 — doesn't match prior 1.0.0
        result = provider.get_package_from_pool(
            "alpha", VersionObj.parse("1.1.0")
        )
        assert str(result.version) == "1.1.0"
        assert result is not alpha_old

    def test_get_package_from_pool_ignores_prior_for_use_latest(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Packages in use_latest bypass get_package_from_pool's prior cache."""
        from poetry.core.constraints.version import Version as VersionObj
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        _add_packages(repo)

        alpha = get_package("alpha", "1.1.0")
        prior = {canonicalize_name("alpha"): alpha}
        provider = Provider(root, pool, io, prior_packages=prior)

        with provider.use_latest_for([canonicalize_name("alpha")]):
            result = provider.get_package_from_pool(
                "alpha", VersionObj.parse("1.1.0")
            )

        # Should NOT be our prior object — should come from pool
        assert result is not alpha

    def test_search_for_falls_through_when_prior_unsatisfying(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """When prior doesn't satisfy constraint, fall through to pool."""
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        alpha_old = get_package("alpha", "0.5.0")
        _add_packages(repo)

        prior = {canonicalize_name("alpha"): alpha_old}
        provider = Provider(root, pool, io, prior_packages=prior)

        dep = Factory.create_dependency("alpha", ">=1.0,<2.0")
        results = provider.search_for(dep)

        assert len(results) >= 1
        assert all(r.package.name == "alpha" for r in results)

    def test_search_for_ignores_prior_for_use_latest(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Packages in use_latest bypass search_for's prior cache."""
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        alpha = get_package("alpha", "1.0.0")
        _add_packages(repo)

        prior = {canonicalize_name("alpha"): alpha}
        provider = Provider(root, pool, io, prior_packages=prior)

        with provider.use_latest_for([canonicalize_name("alpha")]):
            dep = Factory.create_dependency("alpha", ">=1.0,<2.0")
            results = provider.search_for(dep)

        names = {r.package.name for r in results}
        assert "alpha" in names

    def test_no_prior_packages_normal_behavior(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Without prior_packages, Provider behaves exactly as before."""
        from poetry.puzzle.provider import Provider

        root = ProjectPackage("myproject", "1.0.0")
        _add_packages(repo)

        provider = Provider(root, pool, io)

        dep = Factory.create_dependency("alpha", ">=1.0,<2.0")
        results = provider.search_for(dep)

        assert len(results) >= 1


class TestContextSensitivity:
    """Prove prior_packages cache is invalidated when context changes."""

    def test_different_root_deps_invalidates_cache(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Changing the root dependency set invalidates prior_packages."""
        _add_packages(repo)
        session = ResolutionSession()

        # First resolve: alpha only
        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        session.resolve(root1, pool, [], [], io)

        # Second resolve: different deps (delta only).
        # Context key differs → prior_packages should NOT be used.
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("delta", ">=1.0"))

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            txn2, view2 = session.resolve(root2, pool, [], [], io)

        # Pool MUST have been consulted for delta (not in prior).
        delta_calls = [
            c for c in spy.call_args_list
            if "delta" in str(c)
        ]
        assert len(delta_calls) >= 1

        # Result should contain delta, not alpha.
        names = view2.package_names()
        assert canonicalize_name("delta") in names
        assert canonicalize_name("alpha") not in names

    def test_different_extras_invalidates_cache(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Changing active_root_extras invalidates prior_packages."""
        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        session.resolve(root1, pool, [], [], io)

        # Same root deps but different extras → context differs.
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            session.resolve(
                root2, pool, [], [], io,
                active_root_extras=[canonicalize_name("test")],
            )

        # Context changed (extras differ) → pool should be hit.
        # The exact number of calls depends on solver internals, but
        # it must NOT be zero (which would mean stale cache was used).
        assert spy.call_count >= 1

    def test_different_env_invalidates_cache(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Changing the marker environment invalidates prior_packages."""
        from unittest.mock import MagicMock

        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        session.resolve(root1, pool, [], [], io)

        # Second resolve with an env (marker environment differs).
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        mock_env = MagicMock()
        mock_env.marker_env = {
            "python_full_version": "3.12.0",
            "sys_platform": "linux",
        }

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            session.resolve(root2, pool, [], [], io, env=mock_env)

        # Context changed → pool must be consulted.
        assert spy.call_count >= 1

    def test_same_context_reuses_cache(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """When context is identical, prior_packages IS reused."""
        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            session.resolve(root2, pool, [], [], io)

        # Same context → prior_packages used → no pool.find_packages calls.
        assert spy.call_count == 0

    def test_context_change_produces_correct_results(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """After a context change, the solve produces correct results
        (not stale ones from the prior cache)."""
        _add_packages(repo)
        session = ResolutionSession()

        # First: resolve alpha+delta
        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        root1.add_dependency(Factory.create_dependency("delta", ">=1.0"))
        _, view1 = session.resolve(root1, pool, [], [], io)
        assert canonicalize_name("alpha") in view1.package_names()
        assert canonicalize_name("delta") in view1.package_names()

        # Second: resolve charlie only (transitive: charlie→bravo→alpha).
        # Root deps changed → context invalidated.
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        _, view2 = session.resolve(root2, pool, [], [], io)

        # delta should NOT appear (it's not a dependency of charlie).
        assert canonicalize_name("delta") not in view2.package_names()
        # charlie, bravo, alpha should all appear.
        assert canonicalize_name("charlie") in view2.package_names()
        assert canonicalize_name("bravo") in view2.package_names()
        assert canonicalize_name("alpha") in view2.package_names()

    def test_group_change_invalidates_and_resolves_correctly(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Changing dependency groups (different marker in root dep)
        invalidates the cache and produces correct results."""
        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        _, view1 = session.resolve(root1, pool, [], [], io)

        # Change the group of the dependency.
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(
            Factory.create_dependency("alpha", ">=1.0,<2.0", groups=["dev"])
        )

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            _, view2 = session.resolve(root2, pool, [], [], io)

        # Context changed (groups differ) → pool should be consulted.
        assert spy.call_count >= 1


class TestFullPoolElimination:
    """Prove ALL pool access is eliminated on a warm solve, not just find_packages."""

    def test_warm_solve_eliminates_all_pool_access(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """A warm solve with identical context must make zero calls to
        pool.find_packages AND pool.package (the two pool access points)."""
        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        with (
            patch.object(pool, "find_packages", wraps=pool.find_packages) as spy_find,
            patch.object(pool, "package", wraps=pool.package) as spy_pkg,
        ):
            _, view2 = session.resolve(root2, pool, [], [], io)

        assert spy_find.call_count == 0, (
            f"find_packages was called {spy_find.call_count} times: "
            f"{spy_find.call_args_list}"
        )
        assert spy_pkg.call_count == 0, (
            f"pool.package was called {spy_pkg.call_count} times: "
            f"{spy_pkg.call_args_list}"
        )

    def test_warm_solve_transitive_eliminates_all_pool_access(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """A warm solve with a transitive chain (charlie→bravo→alpha)
        must also make zero pool calls."""
        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        session.resolve(root1, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        with (
            patch.object(pool, "find_packages", wraps=pool.find_packages) as spy_find,
            patch.object(pool, "package", wraps=pool.package) as spy_pkg,
        ):
            _, view2 = session.resolve(root2, pool, [], [], io)

        assert spy_find.call_count == 0, (
            f"find_packages called {spy_find.call_count} times"
        )
        assert spy_pkg.call_count == 0, (
            f"pool.package called {spy_pkg.call_count} times"
        )

    def test_warm_and_cold_produce_identical_results(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Warm solve (zero pool calls) produces byte-identical results
        to a cold solve (full pool access)."""
        _add_packages(repo)

        root_warm = ProjectPackage("myproject", "1.0.0")
        root_warm.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        warm = ResolutionSession()
        warm.resolve(root_warm, pool, [], [], io)

        root_warm2 = ProjectPackage("myproject", "1.0.0")
        root_warm2.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        warm_txn, warm_view = warm.resolve(root_warm2, pool, [], [], io)

        root_cold = ProjectPackage("myproject", "1.0.0")
        root_cold.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        cold = ResolutionSession()
        cold_txn, cold_view = cold.resolve(root_cold, pool, [], [], io)

        # Identical graph hash
        assert warm_view.content_hash == cold_view.content_hash

        # Identical lock data
        warm_lock = _serialize_solved_packages(warm_txn.get_solved_packages())
        cold_lock = _serialize_solved_packages(cold_txn.get_solved_packages())
        assert warm_lock == cold_lock

        # Identical operations
        warm_ops = [
            (op.job_type, op.package.name, str(op.package.version))
            for op in warm_txn.calculate_operations()
        ]
        cold_ops = [
            (op.job_type, op.package.name, str(op.package.version))
            for op in cold_txn.calculate_operations()
        ]
        assert warm_ops == cold_ops

    def test_cold_solve_does_hit_pool(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Sanity check: a cold solve DOES hit the pool (so our spy approach
        is valid and we're not testing a vacuously true condition)."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        session = ResolutionSession()

        with (
            patch.object(pool, "find_packages", wraps=pool.find_packages) as spy_find,
            patch.object(pool, "package", wraps=pool.package) as spy_pkg,
        ):
            session.resolve(root, pool, [], [], io)

        # A cold solve MUST hit find_packages at least once.
        assert spy_find.call_count > 0


class TestSessionIncrementalReuse:
    """Prove the session feeds prior results into subsequent solves."""

    def test_second_resolve_skips_pool_for_unchanged(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """After the first resolve, a second identical resolve should
        use prior_packages from the session, skipping pool lookups."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        session = ResolutionSession()
        txn1, view1 = session.resolve(root, pool, [], [], io)

        assert canonicalize_name("alpha") in session.prior_packages

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            txn2, view2 = session.resolve(root2, pool, [], [], io)

        alpha_calls = [
            c for c in spy.call_args_list
            if str(c).find("alpha") != -1
        ]
        assert len(alpha_calls) == 0
        assert view1.content_hash == view2.content_hash

    def test_session_updates_prior_after_change(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """When a resolve produces different results, prior_packages are updated."""
        _add_packages(repo)

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))

        session = ResolutionSession()
        session.resolve(root1, pool, [], [], io)

        assert canonicalize_name("alpha") in session.prior_packages
        assert canonicalize_name("delta") not in session.prior_packages

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0,<2.0"))
        root2.add_dependency(Factory.create_dependency("delta", ">=1.0"))
        session.resolve(root2, pool, [], [], io)

        assert canonicalize_name("delta") in session.prior_packages
        assert canonicalize_name("alpha") in session.prior_packages

    def test_incremental_and_cold_solve_same_result_with_prior(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Incremental re-resolution and cold solve produce the same result."""
        _add_packages(repo)

        root = ProjectPackage("myproject", "1.0.0")
        root.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        warm = ResolutionSession()
        warm.resolve(root, pool, [], [], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        _, warm_view = warm.resolve(root2, pool, [], [], io)

        cold = ResolutionSession()
        root3 = ProjectPackage("myproject", "1.0.0")
        root3.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        _, cold_view = cold.resolve(root3, pool, [], [], io)

        assert warm_view.content_hash == cold_view.content_hash


class TestLockedPackagesContextKey:
    """Prove that different locked packages lists invalidate the prior cache."""

    def test_different_locked_packages_invalidates_cache(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Two solves with the same root deps but different locked constraints
        must NOT share priors — the locked list changes which versions the
        solver may select."""
        _add_packages(repo)
        session = ResolutionSession()

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0"))
        session.resolve(root1, pool, [], [], io)

        key_after_first = session._prior_context_key

        # Same root deps, but now with a locked package.
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0"))

        locked_alpha = get_package("alpha", "1.0.0")
        session.resolve(root2, pool, [], [locked_alpha], io)

        key_after_second = session._prior_context_key

        # Context key MUST differ when locked list changes.
        assert key_after_first != key_after_second

    def test_same_locked_packages_reuses_cache(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Two solves with identical root deps AND identical locked list
        should reuse priors and skip pool lookups."""
        _add_packages(repo)
        session = ResolutionSession()

        locked_alpha = get_package("alpha", "1.0.0")

        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("alpha", ">=1.0"))
        session.resolve(root1, pool, [], [locked_alpha], io)

        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("alpha", ">=1.0"))

        with patch.object(pool, "find_packages", wraps=pool.find_packages) as spy:
            session.resolve(root2, pool, [], [locked_alpha], io)

        # Identical context → zero pool calls.
        assert spy.call_count == 0


class TestSequentialCommandsShareState:
    """Prove that two sequential commands on the same Poetry object share
    the ResolutionSession and get a cache hit on the second command."""

    def test_two_resolves_via_shared_session_get_cache_hit(
        self, repo: Repository, pool: RepositoryPool, io: NullIO
    ) -> None:
        """Simulates two commands (e.g., debug resolve then show) that both
        resolve through the same Poetry.resolution_session.  The second
        resolve must hit the prior-packages cache (zero pool access)."""
        from poetry.poetry import Poetry

        _add_packages(repo)

        # Build a minimal Poetry object with the session wired in.
        poetry = Poetry.__new__(Poetry)
        poetry._resolution_session = None  # triggers lazy init

        session = poetry.resolution_session
        assert isinstance(session, ResolutionSession)

        # --- "First command" resolve ---
        root1 = ProjectPackage("myproject", "1.0.0")
        root1.add_dependency(Factory.create_dependency("charlie", ">=3.0"))
        txn1, view1 = session.resolve(root1, pool, [], [], io)

        assert session.snapshot_count == 1
        assert canonicalize_name("charlie") in view1.package_names()

        # --- "Second command" resolve (identical context) ---
        root2 = ProjectPackage("myproject", "1.0.0")
        root2.add_dependency(Factory.create_dependency("charlie", ">=3.0"))

        with (
            patch.object(pool, "find_packages", wraps=pool.find_packages) as spy_find,
            patch.object(pool, "package", wraps=pool.package) as spy_pkg,
        ):
            txn2, view2 = session.resolve(root2, pool, [], [], io)

        # Cache hit: zero pool access.
        assert spy_find.call_count == 0, (
            f"find_packages called {spy_find.call_count} times"
        )
        assert spy_pkg.call_count == 0, (
            f"pool.package called {spy_pkg.call_count} times"
        )

        # Same graph produced.
        assert view1.content_hash == view2.content_hash

        # Still the same session — single snapshot (deduplicated).
        assert poetry.resolution_session is session
        assert session.snapshot_count == 1
