from __future__ import annotations

from typing import TYPE_CHECKING

from cleo.io.null_io import NullIO
from poetry.repositories import RepositoryPool

from tests.helpers import TestExecutor
from tests.helpers import get_dependency
from tests.helpers import get_package


if TYPE_CHECKING:
    from poetry.poetry import Poetry
    from tests.helpers import TestRepository
    from tests.types import CommandTesterFactory
    from tests.types import ProjectFactory


PYPROJECT_CONTENT = """\
[tool.poetry]
name = "shared-session"
version = "1.0.0"
description = "Session tests."
authors = ["Tests <tests@example.com>"]

[tool.poetry.dependencies]
python = "^3.10"
a = "^1.0"
"""


def _project(project_factory: ProjectFactory, name: str) -> Poetry:
    return project_factory(
        name=name,
        pyproject_content=PYPROJECT_CONTENT,
        install_deps=False,
    )


def _add_packages(repo: TestRepository) -> None:
    package_a = get_package("a", "1.0")
    package_a.add_dependency(get_dependency("b", "^1.0"))
    package_b = get_package("b", "1.0")

    repo.add_package(package_a)
    repo.add_package(package_b)


def _executor_bytes(executor: TestExecutor) -> bytes:
    lines = [
        *(f"install {package.complete_name} {package.version}".encode("utf-8") for package in executor.installations),
        *(f"update {package.complete_name} {package.version}".encode("utf-8") for package in executor.updates),
        *(f"remove {package.complete_name} {package.version}".encode("utf-8") for package in executor.removals),
    ]
    return b"\n".join(lines)


def test_debug_resolve_reuses_shared_prepared_graph_across_commands(
    command_tester_factory: CommandTesterFactory,
    project_factory: ProjectFactory,
    repo: TestRepository,
) -> None:
    _add_packages(repo)

    poetry = _project(project_factory, "resolution-debug-resolve")

    first = command_tester_factory("debug resolve", poetry=poetry)
    first.execute()
    first_output = first.io.fetch_output()
    first_stats = poetry.resolution_session.stats()

    second = command_tester_factory("debug resolve", poetry=poetry)
    second.execute()
    second_stats = poetry.resolution_session.stats()

    assert second.io.fetch_output() == first_output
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


def test_lock_reuses_shared_graph_without_changing_lock_bytes(
    command_tester_factory: CommandTesterFactory,
    project_factory: ProjectFactory,
    repo: TestRepository,
) -> None:
    _add_packages(repo)

    cold = _project(project_factory, "resolution-lock-cold")
    warm = _project(project_factory, "resolution-lock-warm")

    command_tester_factory("lock", poetry=cold).execute()
    baseline_lock_bytes = cold.locker.lock.read_bytes()

    command_tester_factory("debug resolve", poetry=warm).execute()
    warm_after_resolve = warm.resolution_session.stats()

    command_tester_factory("lock", poetry=warm).execute()
    warm_after_lock = warm.resolution_session.stats()

    assert warm.locker.lock.read_bytes() == baseline_lock_bytes
    assert warm_after_resolve.graph_misses > 0
    assert warm_after_resolve.template_misses > 0
    assert warm_after_lock.graph_misses > warm_after_resolve.graph_misses
    assert warm_after_lock.template_misses == warm_after_resolve.template_misses
    assert warm_after_lock.template_hits > warm_after_resolve.template_hits


def test_install_reuses_shared_graph_without_changing_operation_bytes(
    command_tester_factory: CommandTesterFactory,
    project_factory: ProjectFactory,
    repo: TestRepository,
    env,
) -> None:
    _add_packages(repo)

    cold = _project(project_factory, "resolution-install-cold")
    cold_executor = TestExecutor(env, cold.pool, cold.config, NullIO())
    command_tester_factory(
        "install", poetry=cold, executor=cold_executor
    ).execute("--no-root")
    baseline_lock_bytes = cold.locker.lock.read_bytes()
    baseline_install_bytes = _executor_bytes(cold_executor)

    warm = _project(project_factory, "resolution-install-warm")
    warm_executor = TestExecutor(env, warm.pool, warm.config, NullIO())

    command_tester_factory("debug resolve", poetry=warm).execute()
    warm_after_resolve = warm.resolution_session.stats()

    command_tester_factory(
        "install", poetry=warm, executor=warm_executor
    ).execute("--no-root")
    warm_after_install = warm.resolution_session.stats()

    assert warm.locker.lock.read_bytes() == baseline_lock_bytes
    assert _executor_bytes(warm_executor) == baseline_install_bytes
    assert warm_after_install.graph_misses > warm_after_resolve.graph_misses
    assert warm_after_install.template_misses == warm_after_resolve.template_misses
    assert warm_after_install.template_hits > warm_after_resolve.template_hits


def test_poetry_resolution_session_is_invalidated_when_pool_or_config_changes(
    command_tester_factory: CommandTesterFactory,
    project_factory: ProjectFactory,
    repo: TestRepository,
) -> None:
    _add_packages(repo)

    poetry = _project(project_factory, "resolution-session-invalidation")
    command_tester_factory("debug resolve", poetry=poetry).execute()

    first_session = poetry.resolution_session
    assert first_session.stats().template_misses > 0

    new_pool = RepositoryPool(config=poetry.config)
    new_pool.add_repository(repo)
    poetry.set_pool(new_pool)

    second_session = poetry.resolution_session
    assert second_session is not first_session
    assert second_session.dependency_graph_store is not first_session.dependency_graph_store
    assert second_session.stats().graph_misses == 0
    assert second_session.stats().graph_hits == 0
    assert second_session.stats().template_misses == 0
    assert second_session.stats().template_hits == 0
    assert second_session.stats().search_fallbacks == 0
    assert second_session.stats().complete_fallbacks == 0
    assert second_session.stats().incompatibility_fallbacks == 0

    poetry.set_config(poetry.config)

    third_session = poetry.resolution_session
    assert third_session is not second_session
    assert third_session.dependency_graph_store is not second_session.dependency_graph_store
    assert third_session.stats().graph_misses == 0
    assert third_session.stats().graph_hits == 0
    assert third_session.stats().template_misses == 0
    assert third_session.stats().template_hits == 0
    assert third_session.stats().search_fallbacks == 0
    assert third_session.stats().complete_fallbacks == 0
    assert third_session.stats().incompatibility_fallbacks == 0
