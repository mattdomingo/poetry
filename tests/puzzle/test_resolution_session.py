from __future__ import annotations

import shutil

from typing import TYPE_CHECKING

from packaging.utils import canonicalize_name
from poetry.core.version.markers import parse_marker

from poetry.factory import Factory
from poetry.mixology.version_solver import VersionSolver
from poetry.packages import DependencyPackage
from poetry.puzzle import ResolutionSession
from poetry.puzzle import Solver
from poetry.repositories import RepositoryPool
from poetry.repositories.repository import Repository
from poetry.utils.env import MockEnv
from tests.helpers import get_dependency
from tests.helpers import get_package


if TYPE_CHECKING:
    from pathlib import Path

    from cleo.io.null_io import NullIO
    from poetry.core.packages.package import Package
    from poetry.core.packages.project_package import ProjectPackage
    from poetry.puzzle.transaction import Transaction
    from pytest_mock import MockerFixture
    from poetry.repositories import Repository
    from poetry.repositories import RepositoryPool
    from tests.types import FixtureDirGetter


def _snapshot(transaction: Transaction) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    solved_packages = transaction.get_solved_packages()

    return tuple(
        sorted(
            (
                package.complete_name,
                package.version.text,
                tuple(
                    sorted(
                        f"{group}:{marker}"
                        for group, marker in info.markers.items()
                    )
                ),
            )
            for package, info in solved_packages.items()
        )
    )


def _solve(
    root: ProjectPackage,
    pool: RepositoryPool,
    io: NullIO,
    session: ResolutionSession,
    *,
    locked: list[Package] | None = None,
    active_root_extras: list[str] | None = None,
    env: MockEnv | None = None,
) -> Transaction:
    solver = Solver(
        root,
        pool,
        [],
        locked or [],
        io,
        active_root_extras=active_root_extras,
        resolution_session=session,
    )

    if env is not None:
        with solver.use_environment(env):
            return solver.solve()

    return solver.solve()


def test_resolution_session_reuses_prepared_graph_for_identical_solves(
    package: ProjectPackage, pool: RepositoryPool, repo: Repository, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", "^1.0"))

    package_a = get_package("a", "1.0")
    package_a.add_dependency(get_dependency("b", "^1.0"))
    package_b = get_package("b", "1.0")

    repo.add_package(package_a)
    repo.add_package(package_b)

    session = ResolutionSession()

    first = _solve(package, pool, io, session)
    first_stats = session.stats()

    second = _solve(package, pool, io, session)
    second_stats = session.stats()

    assert _snapshot(second) == _snapshot(first)
    assert second_stats.graph_misses == first_stats.graph_misses
    assert second_stats.graph_hits > first_stats.graph_hits
    assert second_stats.template_misses == first_stats.template_misses
    assert second_stats.template_hits == first_stats.template_hits
    assert second_stats.search_fallbacks == first_stats.search_fallbacks == 0
    assert second_stats.complete_fallbacks == first_stats.complete_fallbacks == 0
    assert (
        second_stats.incompatibility_fallbacks
        == first_stats.incompatibility_fallbacks
        == 0
    )


def test_resolution_session_shares_store_objects_across_solver_instances(
    package: ProjectPackage, pool: RepositoryPool, repo: Repository, io: NullIO
) -> None:
    package_a = get_package("a", "1.0")
    repo.add_package(package_a)

    session = ResolutionSession()
    solver_one = Solver(package, pool, [], [], io, resolution_session=session)
    solver_two = Solver(package, pool, [], [], io, resolution_session=session)
    dependency_package = DependencyPackage(get_dependency("a", "^1.0"), package_a)
    graph_one = solver_one.provider.build_graph()
    graph_two = solver_two.provider.build_graph()

    template_one = session.dependency_graph_store.get_template(
        solver_one.provider, dependency_package
    )
    template_two = session.dependency_graph_store.get_template(
        solver_two.provider, dependency_package
    )

    assert (
        solver_one.provider.session.dependency_graph_store
        is solver_two.provider.session.dependency_graph_store
    )
    assert graph_one is graph_two
    assert session.stats().graph_misses == 1
    assert session.stats().graph_hits == 1
    assert template_one is template_two
    assert session.stats().search_fallbacks == 0
    assert session.stats().complete_fallbacks == 0
    assert session.stats().incompatibility_fallbacks == 0


def test_resolution_session_builds_graph_before_version_solver_runs(
    package: ProjectPackage,
    pool: RepositoryPool,
    repo: Repository,
    io: NullIO,
    mocker: MockerFixture,
) -> None:
    package.add_dependency(get_dependency("a", "^1.0"))

    package_a = get_package("a", "1.0")
    package_a.add_dependency(get_dependency("b", "^1.0"))
    package_b = get_package("b", "1.0")

    repo.add_package(package_a)
    repo.add_package(package_b)

    session = ResolutionSession()
    solver = Solver(package, pool, [], [], io, resolution_session=session)

    materialize_spy = mocker.spy(solver.provider, "_materialize_package")
    search_spy = mocker.spy(solver.provider, "_search_for_candidates")
    pool_spy = mocker.spy(solver.provider, "get_package_from_pool")

    solver.provider.build_graph()

    assert materialize_spy.call_count > 0
    assert search_spy.call_count > 0
    assert pool_spy.call_count > 0

    materialize_spy.reset_mock()
    search_spy.reset_mock()
    pool_spy.reset_mock()

    result = VersionSolver(package, solver.provider).solve()

    assert {resolved.name for resolved in result.packages} == {"a", "b"}
    materialize_spy.assert_not_called()
    search_spy.assert_not_called()
    pool_spy.assert_not_called()
    stats = session.stats()
    assert stats.search_fallbacks == 0
    assert stats.complete_fallbacks == 0
    assert stats.incompatibility_fallbacks == 0


def test_resolution_session_records_fallbacks_when_graph_entries_are_missing(
    package: ProjectPackage,
    pool: RepositoryPool,
    repo: Repository,
    io: NullIO,
) -> None:
    package.add_dependency(get_dependency("a", "^1.0"))

    package_a = get_package("a", "1.0")
    package_b = get_package("b", "1.0")
    package_a.add_dependency(get_dependency("b", "^1.0"))

    repo.add_package(package_a)
    repo.add_package(package_b)

    session = ResolutionSession()
    solver = Solver(package, pool, [], [], io, resolution_session=session)

    graph = solver.provider.build_graph()
    dependency = get_dependency("a", "^1.0")
    search_key = solver.provider._dependency_search_key(dependency)
    assert search_key in graph.search_results
    del graph.search_results[search_key]

    dependency_package = solver.provider.search_for(dependency)[0]
    package_key = solver.provider._prepared_package_key(dependency_package)
    assert package_key in graph.packages
    del graph.packages[package_key]

    solver.provider.complete_package(dependency_package)
    solver.provider.incompatibilities_for(dependency_package)

    stats = session.stats()
    assert stats.search_fallbacks == 1
    assert stats.complete_fallbacks == 1
    assert stats.incompatibility_fallbacks == 1


def test_resolution_session_prepares_direct_origin_candidates_before_solve(
    package: ProjectPackage,
    pool: RepositoryPool,
    repo: Repository,
    io: NullIO,
    mocker: MockerFixture,
    fixture_dir: FixtureDirGetter,
    tmp_path: Path,
) -> None:
    project_dir = shutil.copytree(
        fixture_dir("git") / "github.com" / "demo" / "demo",
        tmp_path / "project",
    )
    package.add_dependency(
        Factory.create_dependency("demo", {"path": project_dir.as_posix()})
    )

    repo.add_package(get_package("pendulum", "2.0.3"))

    session = ResolutionSession()
    solver = Solver(package, pool, [], [], io, resolution_session=session)

    direct_origin_spy = mocker.spy(
        solver.provider, "search_for_direct_origin_dependency"
    )
    search_spy = mocker.spy(solver.provider, "_search_for_candidates")

    solver.provider.build_graph()

    assert direct_origin_spy.call_count > 0
    assert search_spy.call_count > 0

    direct_origin_spy.reset_mock()
    search_spy.reset_mock()

    result = VersionSolver(package, solver.provider).solve()

    assert {resolved.name for resolved in result.packages} == {"demo", "pendulum"}
    direct_origin_spy.assert_not_called()
    search_spy.assert_not_called()
    stats = session.stats()
    assert stats.search_fallbacks == 0
    assert stats.complete_fallbacks == 0
    assert stats.incompatibility_fallbacks == 0


def test_resolution_session_reuses_graph_across_equivalent_pool_fingerprints(
    package: ProjectPackage, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", "^1.0"))

    repo_one = Repository("repo")
    repo_one.add_package(get_package("a", "1.0"))
    pool_one = RepositoryPool([repo_one])

    repo_two = Repository("repo")
    repo_two.add_package(get_package("a", "1.0"))
    pool_two = RepositoryPool([repo_two])

    session = ResolutionSession()

    first = _solve(package, pool_one, io, session)
    first_stats = session.stats()

    second = _solve(package, pool_two, io, session)
    second_stats = session.stats()

    assert _snapshot(second) == _snapshot(first)
    assert second_stats.graph_misses == first_stats.graph_misses
    assert second_stats.graph_hits > first_stats.graph_hits


def test_resolution_session_invalidates_when_repository_contents_change_in_place(
    package: ProjectPackage, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", "*"))

    repo = Repository("repo")
    repo.add_package(get_package("a", "1.0"))
    pool = RepositoryPool([repo])

    session = ResolutionSession()

    first = _solve(package, pool, io, session)
    first_stats = session.stats()

    repo.add_package(get_package("a", "2.0"))

    second = _solve(package, pool, io, session)
    second_stats = session.stats()

    assert _snapshot(second) != _snapshot(first)
    assert second_stats.graph_misses == first_stats.graph_misses + 1


def test_resolution_session_incremental_group_reresolution_beats_cold_solve(
    package: ProjectPackage, pool: RepositoryPool, repo: Repository, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", "^1.0"))
    package.add_dependency(get_dependency("b", "^1.0", groups=["dev"]))

    package_a = get_package("a", "1.0")
    package_a.add_dependency(get_dependency("shared", "^1.0"))
    package_b = get_package("b", "1.0")
    package_b.add_dependency(get_dependency("shared", "^1.0"))
    shared = get_package("shared", "1.0")

    repo.add_package(package_a)
    repo.add_package(package_b)
    repo.add_package(shared)

    main_root = package.with_dependency_groups(["main"], only=True)
    all_root = package.with_dependency_groups(["main", "dev"], only=True)

    warm_session = ResolutionSession()
    _ = _solve(main_root, pool, io, warm_session)
    warm_before = warm_session.stats()
    warm = _solve(all_root, pool, io, warm_session)
    warm_after = warm_session.stats()

    cold_session = ResolutionSession()
    cold = _solve(all_root, pool, io, cold_session)
    cold_stats = cold_session.stats()

    assert _snapshot(warm) == _snapshot(cold)
    assert warm_after.graph_misses == warm_before.graph_misses + 1
    assert cold_stats.graph_misses == 1
    assert (
        warm_after.template_misses - warm_before.template_misses
        < cold_stats.template_misses
    )


def test_resolution_session_incremental_marker_reresolution_beats_cold_solve(
    package: ProjectPackage, pool: RepositoryPool, repo: Repository, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", "^1.0"))

    package_a = get_package("a", "1.0")
    dep_linux = get_dependency("b", "^1.0")
    dep_linux.marker = parse_marker("sys_platform == 'linux'")
    package_a.add_dependency(dep_linux)
    dep_darwin = get_dependency("c", "^1.0")
    dep_darwin.marker = parse_marker("sys_platform == 'darwin'")
    package_a.add_dependency(dep_darwin)

    package_b = get_package("b", "1.0")
    package_c = get_package("c", "1.0")

    repo.add_package(package_a)
    repo.add_package(package_b)
    repo.add_package(package_c)

    warm_session = ResolutionSession()
    _ = _solve(
        package,
        pool,
        io,
        warm_session,
        env=MockEnv(platform="linux", marker_env={"sys_platform": "linux"}),
    )
    warm_before = warm_session.stats()
    warm = _solve(
        package,
        pool,
        io,
        warm_session,
        env=MockEnv(platform="darwin", marker_env={"sys_platform": "darwin"}),
    )
    warm_after = warm_session.stats()

    cold_session = ResolutionSession()
    cold = _solve(
        package,
        pool,
        io,
        cold_session,
        env=MockEnv(platform="darwin", marker_env={"sys_platform": "darwin"}),
    )
    cold_stats = cold_session.stats()

    assert _snapshot(warm) == _snapshot(cold)
    assert warm_after.graph_misses == warm_before.graph_misses + 1
    assert cold_stats.graph_misses == 1
    assert (
        warm_after.template_misses - warm_before.template_misses
        < cold_stats.template_misses
    )


def test_resolution_session_incremental_extra_reresolution_beats_cold_solve(
    package: ProjectPackage, pool: RepositoryPool, repo: Repository, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", ">=1.0"))

    dep_extra = get_dependency("a", "^1.0", optional=True)
    dep_extra.marker = parse_marker("extra == 'foo'")
    package.extras = {canonicalize_name("foo"): [dep_extra]}
    package.add_dependency(dep_extra)

    package_a1 = get_package("a", "1.0")
    package_a2 = get_package("a", "2.0")

    repo.add_package(package_a1)
    repo.add_package(package_a2)

    locked = [package_a1.clone(), package_a2.clone()]

    warm_session = ResolutionSession()
    _ = _solve(
        package,
        pool,
        io,
        warm_session,
        locked=locked,
        env=MockEnv(),
    )
    warm_before = warm_session.stats()
    warm = _solve(
        package,
        pool,
        io,
        warm_session,
        locked=locked,
        active_root_extras=["foo"],
        env=MockEnv(),
    )
    warm_after = warm_session.stats()

    cold_session = ResolutionSession()
    cold = _solve(
        package,
        pool,
        io,
        cold_session,
        locked=locked,
        active_root_extras=["foo"],
        env=MockEnv(),
    )
    cold_stats = cold_session.stats()

    assert _snapshot(warm) == _snapshot(cold)
    assert warm_after.graph_misses == warm_before.graph_misses + 1
    assert cold_stats.graph_misses == 1
    assert (
        warm_after.template_misses - warm_before.template_misses
        < cold_stats.template_misses
    )


def test_resolution_session_incremental_locked_reresolution_beats_cold_solve(
    package: ProjectPackage, pool: RepositoryPool, repo: Repository, io: NullIO
) -> None:
    package.add_dependency(get_dependency("a", ">=1.0"))

    package_a1 = get_package("a", "1.0")
    package_a2 = get_package("a", "2.0")

    repo.add_package(package_a1)
    repo.add_package(package_a2)

    warm_session = ResolutionSession()
    _ = _solve(package, pool, io, warm_session, locked=[package_a1.clone()])
    warm_before = warm_session.stats()
    warm = _solve(package, pool, io, warm_session, locked=[package_a2.clone()])
    warm_after = warm_session.stats()

    cold_session = ResolutionSession()
    cold = _solve(package, pool, io, cold_session, locked=[package_a2.clone()])
    cold_stats = cold_session.stats()

    assert _snapshot(warm) == _snapshot(cold)
    assert warm_after.graph_misses == warm_before.graph_misses + 1
    assert cold_stats.graph_misses == 1
    assert (
        warm_after.template_misses - warm_before.template_misses
        < cold_stats.template_misses
    )
