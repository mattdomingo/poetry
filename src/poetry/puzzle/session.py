from __future__ import annotations

import hashlib
import json

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

from poetry.repositories.cached_repository import CachedRepository
from poetry.repositories.exceptions import PackageNotFoundError
from poetry.repositories.repository import Repository


if TYPE_CHECKING:
    from packaging.utils import NormalizedName
    from poetry.core.constraints.version import Version
    from poetry.core.packages.dependency import Dependency
    from poetry.core.packages.package import Package
    from poetry.core.packages.project_package import ProjectPackage
    from poetry.mixology.incompatibility import Incompatibility
    from poetry.packages import DependencyPackage
    from poetry.repositories import RepositoryPool

    from poetry.puzzle.provider import GraphView


@dataclass(frozen=True)
class PreparedPackage:
    dependency_package: DependencyPackage
    incompatibilities: tuple[Incompatibility, ...]


class PreparedDependencyGraph:
    def __init__(self) -> None:
        self.packages: dict[tuple[str, ...], PreparedPackage] = {}
        self.search_results: dict[
            tuple[str, str | None, str | None, str | None, str | None],
            tuple[Package, ...],
        ] = {}


@dataclass(frozen=True)
class DependencyGraphTemplate:
    package: Package
    raw_dependencies: tuple[Dependency, ...]
    base_dependency: Dependency | None
    found_extras: frozenset[NormalizedName]


@dataclass(frozen=True)
class DependencyGraphStoreStats:
    graph_hits: int
    graph_misses: int
    template_hits: int
    template_misses: int
    pool_hits: int
    pool_misses: int
    search_fallbacks: int
    complete_fallbacks: int
    incompatibility_fallbacks: int


class DependencyGraphStore:
    """Session-local cache for reusable resolution artifacts.

    The store owns the immutable prepared graphs keyed by full solve context,
    along with lower-level package/template caches that let a changed solve
    rebuild only the graph pieces that actually need to change.
    """

    def __init__(self) -> None:
        self._graphs: dict[str, PreparedDependencyGraph] = {}
        self._templates: dict[tuple[str, ...], DependencyGraphTemplate] = {}
        self._pool_packages: dict[tuple[int, str, str, str | None], Package] = {}
        self._graph_hits = 0
        self._graph_misses = 0
        self._template_hits = 0
        self._template_misses = 0
        self._pool_hits = 0
        self._pool_misses = 0
        self._search_fallbacks = 0
        self._complete_fallbacks = 0
        self._incompatibility_fallbacks = 0

    def stats(self) -> DependencyGraphStoreStats:
        return DependencyGraphStoreStats(
            graph_hits=self._graph_hits,
            graph_misses=self._graph_misses,
            template_hits=self._template_hits,
            template_misses=self._template_misses,
            pool_hits=self._pool_hits,
            pool_misses=self._pool_misses,
            search_fallbacks=self._search_fallbacks,
            complete_fallbacks=self._complete_fallbacks,
            incompatibility_fallbacks=self._incompatibility_fallbacks,
        )

    def get_prepared_graph(
        self,
        key: str,
        builder: Callable[[], PreparedDependencyGraph],
    ) -> PreparedDependencyGraph:
        if key in self._graphs:
            self._graph_hits += 1
            return self._graphs[key]

        self._graph_misses += 1
        graph = builder()
        self._graphs[key] = graph
        return graph

    def get_pool_package(
        self,
        pool: RepositoryPool,
        name: str,
        version: Version,
        repository_name: str | None = None,
    ) -> Package:
        key = (id(pool), name, version.text, repository_name)
        if key in self._pool_packages:
            self._pool_hits += 1
            return self._pool_packages[key].clone()

        self._pool_misses += 1
        package = pool.package(name, version, repository_name=repository_name)
        self._pool_packages[key] = package.clone()
        return package.clone()

    def put_pool_package(
        self,
        pool: RepositoryPool,
        package: Package,
        repository_name: str | None = None,
    ) -> Package:
        key = (id(pool), package.pretty_name, package.version.text, repository_name)
        self._pool_packages[key] = package.clone()
        return package.clone()

    def get_template(
        self, view: GraphView, dependency_package: DependencyPackage
    ) -> DependencyGraphTemplate:
        key = self.template_key(dependency_package)
        if key in self._templates:
            self._template_hits += 1
            return self._templates[key]

        self._template_misses += 1
        template = self._build_template(view, dependency_package)
        self._templates[key] = template
        return template

    def template_key(self, dependency_package: DependencyPackage) -> tuple[str, ...]:
        return self._template_key(dependency_package)

    def dependency_fingerprint(self, dependency: Dependency) -> tuple[str, ...]:
        return self._serialize_dependency(dependency)

    def pool_fingerprint(self, pool: RepositoryPool) -> str:
        payload = []
        for repository in pool.all_repositories:
            repository_payload = {
                "type": f"{type(repository).__module__}.{type(repository).__qualname__}",
                "name": repository.name,
                "priority": pool.get_priority(repository.name).name,
                "url": getattr(repository, "url", None),
            }
            if isinstance(repository, Repository) and not isinstance(
                repository, CachedRepository
            ):
                repository_payload["packages"] = sorted(
                    self.package_fingerprint(package) for package in repository.packages
                )
            payload.append(repository_payload)

        return self.payload_fingerprint(payload)

    def files_fingerprint(self, files: list[dict[str, str]]) -> str:
        return self._files_fingerprint(files)

    def package_fingerprint(self, package: Package) -> str:
        if package.is_root():
            return self._root_fingerprint(package)

        data = {
            "name": package.pretty_name,
            "version": package.version.text,
            "python_versions": package.python_versions,
            "source_type": package.source_type or "",
            "source_url": package.source_url or "",
            "source_reference": package.source_reference or "",
            "source_resolved_reference": package.source_resolved_reference or "",
            "source_subdirectory": package.source_subdirectory or "",
            "features": sorted(package.features),
            "develop": bool(package.develop),
            "files": self._sorted_files(package.files),
            "dependencies": sorted(
                self._serialize_dependency(dep) for dep in package.requires
            ),
            "extras": {
                extra: sorted(self._serialize_dependency(dep) for dep in deps)
                for extra, deps in sorted(package.extras.items())
            },
        }
        return self.payload_fingerprint(data)

    def record_search_fallback(self) -> None:
        self._search_fallbacks += 1

    def record_complete_fallback(self) -> None:
        self._complete_fallbacks += 1

    def record_incompatibility_fallback(self) -> None:
        self._incompatibility_fallbacks += 1

    def payload_fingerprint(self, value: Any) -> str:
        payload = json.dumps(
            self._normalize_payload(value),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _build_template(
        self, view: GraphView, dependency_package: DependencyPackage
    ) -> DependencyGraphTemplate:
        package = dependency_package.package
        dependency = dependency_package.dependency

        if package.is_root():
            resolved_package = package.clone()
            requires = list(resolved_package.all_requires)
        elif package.is_direct_origin():
            resolved_package = package.clone()
            requires = list(resolved_package.requires)
        else:
            repository_name = dependency.source_name
            resolved_package = package.clone()
            resolved_from_pool = False
            for candidate_repository_name in (
                dependency.source_name,
                package.source_reference,
            ):
                try:
                    resolved_package = self.get_pool_package(
                        view.pool,
                        package.pretty_name,
                        package.version,
                        repository_name=candidate_repository_name,
                    )
                except Exception:
                    continue
                else:
                    repository_name = candidate_repository_name
                    resolved_from_pool = True
                    break

            if (
                not resolved_from_pool
                and not package.source_type
                and (dependency.source_name or package.source_reference)
            ):
                raise PackageNotFoundError(
                    f"Package {package.pretty_name} ({package.version}) not found."
                )

            if self._sorted_files(package.files) != self._sorted_files(
                resolved_package.files
            ):
                try:
                    resolved_package = view.pool.refresh(resolved_package)
                except Exception:
                    # Some test-only pools and lockfile-only repositories do not have a
                    # refreshable source for file metadata. Keep the current dependency
                    # payload from the pool, but preserve the locked file metadata.
                    resolved_package = resolved_package.clone()
                    resolved_package.files = list(package.files)
                else:
                    resolved_package = self.put_pool_package(
                        view.pool,
                        resolved_package,
                        repository_name=repository_name,
                    )

            requires = list(resolved_package.requires)

        found_extras: set[NormalizedName] = set()
        optional_dependencies: set[str] = set()
        base_dependency = None

        if dependency.extras:
            stack = sorted(dependency.extras)
            while stack:
                extra = stack.pop()
                if extra in found_extras:
                    continue

                found_extras.add(extra)
                for extra_dependency in resolved_package.extras.get(extra, []):
                    if extra_dependency.name == dependency.name:
                        stack += sorted(extra_dependency.extras)
                    else:
                        optional_dependencies.add(extra_dependency.name)

            resolved_package = resolved_package.with_features(dependency.extras)
            base_dependency = resolved_package.without_features().to_dependency()

        raw_dependencies = []
        for dep in requires:
            if dep.name in view.UNSAFE_PACKAGES:
                continue

            if not resolved_package.is_root() and (
                (dep.is_optional() and dep.name not in optional_dependencies)
                or (
                    dep.in_extras
                    and not set(dep.in_extras).intersection(found_extras)
                )
            ):
                continue

            raw_dependencies.append(dep.clone())

        return DependencyGraphTemplate(
            package=resolved_package.with_dependency_groups([], only=True),
            raw_dependencies=tuple(raw_dependencies),
            base_dependency=base_dependency.clone() if base_dependency else None,
            found_extras=frozenset(found_extras),
        )

    def _template_key(self, dependency_package: DependencyPackage) -> tuple[str, ...]:
        package = dependency_package.package
        dependency = dependency_package.dependency

        if package.is_root():
            return ("root", self._root_fingerprint(package))

        return (
            "package",
            package.pretty_name,
            package.version.text,
            package.source_type or "",
            package.source_url or "",
            package.source_reference or "",
            package.source_resolved_reference or "",
            package.source_subdirectory or "",
            dependency.source_name or "",
            ",".join(sorted(package.features)),
            ",".join(sorted(dependency.extras)),
            self._files_fingerprint(package.files),
            str(bool(package.develop)),
        )

    def _root_fingerprint(self, package: ProjectPackage) -> str:
        data = {
            "name": package.pretty_name,
            "version": package.version.text,
            "python_versions": package.python_versions,
            "dependencies": sorted(
                self._serialize_dependency(dep) for dep in package.all_requires
            ),
            "extras": {
                extra: sorted(self._serialize_dependency(dep) for dep in deps)
                for extra, deps in sorted(package.extras.items())
            },
        }
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _serialize_dependency(self, dependency: Dependency) -> tuple[str, ...]:
        return (
            dependency.complete_name,
            dependency.pretty_constraint,
            str(dependency.constraint),
            str(dependency.marker),
            dependency.python_versions,
            dependency.source_type or "",
            dependency.source_url or "",
            dependency.source_reference or "",
            dependency.source_resolved_reference or "",
            dependency.source_subdirectory or "",
            dependency.source_name or "",
            ",".join(sorted(dependency.groups)),
            ",".join(sorted(dependency.extras)),
            ",".join(sorted(dependency.in_extras)),
            str(bool(dependency.is_optional())),
            str(bool(dependency.allows_prereleases())),
            str(bool(getattr(dependency, "develop", False))),
        )

    def _normalize_payload(self, value: Any) -> Any:
        if value is None or isinstance(value, str | int | float | bool):
            return value

        if isinstance(value, dict):
            return {
                str(key): self._normalize_payload(subvalue)
                for key, subvalue in sorted(value.items(), key=lambda item: str(item[0]))
            }

        if isinstance(value, list | tuple):
            return [self._normalize_payload(item) for item in value]

        if isinstance(value, set | frozenset):
            return sorted(self._normalize_payload(item) for item in value)

        return str(value)

    def _files_fingerprint(self, files: list[dict[str, str]]) -> str:
        if not files:
            return ""

        payload = json.dumps(self._sorted_files(files), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _sorted_files(files: list[dict[str, str]]) -> list[dict[str, str]]:
        return sorted(files, key=lambda file_info: json.dumps(file_info, sort_keys=True))


class ResolutionSession:
    """Owns all resolution caches for one CLI process/session.

    Commands that share a session can reuse prepared graphs when the solve
    inputs are identical and reuse templates/pool packages for incremental
    re-resolution when those inputs change.
    """

    def __init__(self) -> None:
        self._dependency_graph_store = DependencyGraphStore()

    @property
    def dependency_graph_store(self) -> DependencyGraphStore:
        return self._dependency_graph_store

    def graph_view(self, *args: object, **kwargs: object) -> GraphView:
        from poetry.puzzle.provider import GraphView

        kwargs.setdefault("session", self)
        return GraphView(*args, **kwargs)

    def stats(self) -> DependencyGraphStoreStats:
        return self._dependency_graph_store.stats()
