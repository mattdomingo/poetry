from __future__ import annotations

import hashlib
import json

from contextlib import contextmanager
from typing import TYPE_CHECKING

from poetry.puzzle.graph_store import DependencyGraphStore
from poetry.puzzle.graph_store import GraphView


if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator
    from pathlib import Path

    from cleo.io.io import IO
    from packaging.utils import NormalizedName
    from poetry.core.packages.package import Package
    from poetry.core.packages.project_package import ProjectPackage

    from poetry.packages.transitive_package_info import TransitivePackageInfo
    from poetry.puzzle.graph_store import GraphSnapshot
    from poetry.puzzle.transaction import Transaction
    from poetry.repositories import RepositoryPool
    from poetry.utils.env import Env


def _compute_context_key(
    package: ProjectPackage,
    locked: list[Package],
    active_root_extras: Collection[NormalizedName] | None,
    env: Env | None,
) -> str:
    """Deterministic fingerprint of the full solve context.

    Includes root dependency constraints, the locked package list, active
    extras, and the marker environment.  The prior-packages cache is only
    reused when every one of these matches, because any change can alter
    which versions the solver selects.
    """
    parts: dict[str, object] = {}

    # Root dependency specs — sorted for determinism.
    deps = []
    for dep in sorted(package.all_requires, key=lambda d: (d.name, str(d.constraint))):
        deps.append(
            {
                "name": dep.name,
                "constraint": str(dep.constraint),
                "groups": sorted(dep.groups),
                "marker": str(dep.marker),
                "extras": sorted(dep.extras) if dep.extras else [],
            }
        )
    parts["deps"] = deps

    # Locked packages — different locked sets can steer the solver to
    # different versions even when root deps are identical.
    parts["locked"] = sorted(
        f"{p.name}:{p.version}" for p in locked
    )

    # Active root extras.
    parts["extras"] = sorted(active_root_extras) if active_root_extras else []

    # Marker environment — determines which platform-conditional deps are relevant.
    if env is not None:
        parts["marker_env"] = {
            k: str(v) for k, v in sorted(env.marker_env.items())
        }
    else:
        parts["marker_env"] = None

    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResolutionSession:
    """Coordinates solver runs and persists results across commands.

    Lives on the ``Poetry`` object so it survives for the lifetime of
    the CLI process.  Each ``resolve`` call runs the solver, stores
    the result in a ``DependencyGraphStore``, and caches the resolved
    packages so the *next* solve can skip pool lookups for unchanged
    packages.

    The cache is **context-sensitive**: a SHA-256 key is computed from
    the root dependencies, locked package list, active extras, and
    marker environment.  Prior packages are only reused when the key
    matches exactly; any change triggers a full cold solve.
    """

    def __init__(self) -> None:
        self._store = DependencyGraphStore()
        self._prior_packages: dict[NormalizedName, Package] = {}
        self._prior_context_key: str | None = None

    @property
    def store(self) -> DependencyGraphStore:
        return self._store

    @property
    def prior_packages(self) -> dict[NormalizedName, Package]:
        return self._prior_packages

    def resolve(
        self,
        package: ProjectPackage,
        pool: RepositoryPool,
        installed: list[Package],
        locked: list[Package],
        io: IO,
        *,
        use_latest: Collection[NormalizedName] | None = None,
        active_root_extras: Collection[NormalizedName] | None = None,
        env: Env | None = None,
        source_root: Path | None = None,
        load_deferred: bool = True,
    ) -> tuple[Transaction, GraphView]:
        from poetry.puzzle.solver import Solver

        context_key = _compute_context_key(package, locked, active_root_extras, env)

        # Only reuse prior packages when the solve context is identical.
        # When groups, extras, markers, or root deps change, the prior
        # cache is stale and could cause incorrect results.
        if self._prior_context_key == context_key:
            prior = self._prior_packages
        else:
            prior = {}

        solver = Solver(
            package,
            pool,
            installed,
            locked,
            io,
            active_root_extras=active_root_extras,
            prior_packages=prior,
        )

        if not load_deferred:
            solver.provider.load_deferred(False)

        if env is not None:
            ctx = solver.use_environment(env)
        else:
            ctx = _noop_context()

        if source_root is not None:
            src_ctx = solver.provider.use_source_root(source_root=source_root)
        else:
            src_ctx = _noop_context()

        with ctx, src_ctx:
            transaction = solver.solve(use_latest=use_latest)

        solved_packages = transaction.get_solved_packages()
        snapshot = self._store.store(solved_packages)
        view = self._store.view(snapshot.content_hash)

        # Update prior packages and context key for the next resolve.
        self._prior_packages = {pkg.name: pkg for pkg in solved_packages}
        self._prior_context_key = context_key

        return transaction, view

    def get_view(self, content_hash: str) -> GraphView:
        return self._store.view(content_hash)

    def has_snapshot(self, content_hash: str) -> bool:
        return self._store.contains(content_hash)

    @property
    def snapshot_count(self) -> int:
        return self._store.snapshot_count

    def diff_views(self, view_a: GraphView, view_b: GraphView) -> GraphView:
        """Returns view_b; use view_a.diff(view_b) for the diff itself."""
        return view_b


@contextmanager
def _noop_context() -> Iterator[None]:
    yield
