import threading
import time
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest

from serena.project import Project
from serena.workspace_projects import WorkspaceProjectRegistry
from solidlsp.ls_config import LanguageServerId, LanguageServerIdLike


class _Loader:
    """
    Loads mock projects, recording the loaded projects by root.
    """

    def __init__(self) -> None:
        self.loaded: dict[str, list[MagicMock]] = {}
        self.failing_roots: set[str] = set()

    def __call__(self, project_root: str, language_servers: list[LanguageServerIdLike] | None) -> Project:
        if project_root in self.failing_roots:
            raise ValueError(f"cannot load {project_root}")
        project = MagicMock(spec=Project)
        self.loaded.setdefault(project_root, []).append(project)
        return project


@pytest.fixture
def loader() -> _Loader:
    return _Loader()


@pytest.fixture
def registries() -> Iterator[list[WorkspaceProjectRegistry]]:
    created: list[WorkspaceProjectRegistry] = []
    yield created
    for registry in created:
        registry.shutdown()


def _registry(registries: list[WorkspaceProjectRegistry], loader: _Loader, **kwargs) -> WorkspaceProjectRegistry:
    registry = WorkspaceProjectRegistry(loader, **kwargs)
    registries.append(registry)
    return registry


def _wait_until(condition, timeout: float = 5) -> bool:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_tasks_run_in_context_of_their_project(registries: list[WorkspaceProjectRegistry], loader: _Loader) -> None:
    registry = _registry(registries, loader)

    current_project = registry.issue_task("/a", None, registry.get_current_project, name="t").result(timeout=5)

    assert current_project is loader.loaded["/a"][0]
    assert registry.get_current_project() is None
    # the project is reused
    assert registry.issue_task("/a", None, registry.get_current_project, name="t").result(timeout=5) is current_project


def test_tasks_for_different_projects_run_concurrently(registries: list[WorkspaceProjectRegistry], loader: _Loader) -> None:
    registry = _registry(registries, loader)
    release_a = threading.Event()
    order: list[str] = []

    blocking_a = registry.issue_task("/a", None, lambda: release_a.wait(5) and order.append("a1"), name="a1")
    queued_a = registry.issue_task("/a", None, lambda: order.append("a2"), name="a2")
    task_b = registry.issue_task("/b", None, lambda: order.append("b"), name="b")

    # the task for /b completes while /a is blocked; the second task for /a waits for the first
    task_b.result(timeout=5)
    assert order == ["b"]
    release_a.set()
    blocking_a.result(timeout=5)
    queued_a.result(timeout=5)
    assert order == ["b", "a1", "a2"]


def test_idle_projects_are_shut_down_without_further_requests(registries: list[WorkspaceProjectRegistry], loader: _Loader) -> None:
    registry = _registry(registries, loader, idle_ttl_seconds=0.2, eviction_check_interval_seconds=0.05)
    registry.issue_task("/a", None, lambda: None, name="t").result(timeout=5)
    project = loader.loaded["/a"][0]

    assert _wait_until(lambda: project.shutdown.called)

    # a new request loads the project again
    registry.issue_task("/a", None, lambda: None, name="t").result(timeout=5)
    assert len(loader.loaded["/a"]) == 2


def test_least_recently_used_project_is_shut_down_beyond_limit(registries: list[WorkspaceProjectRegistry], loader: _Loader) -> None:
    registry = _registry(registries, loader, max_projects=2)
    for root in ["/a", "/b", "/a", "/c"]:
        registry.issue_task(root, None, lambda: None, name="t").result(timeout=5)

    assert _wait_until(lambda: loader.loaded["/b"][0].shutdown.called)
    loader.loaded["/a"][0].shutdown.assert_not_called()
    loader.loaded["/c"][0].shutdown.assert_not_called()


def test_project_is_reloaded_for_other_language_servers(registries: list[WorkspaceProjectRegistry], loader: _Loader) -> None:
    registry = _registry(registries, loader)
    python, typescript = LanguageServerId.PYTHON, LanguageServerId.TYPESCRIPT
    registry.issue_task("/a", [python], lambda: None, name="t").result(timeout=5)

    # unspecified or identical language servers reuse the project
    registry.issue_task("/a", None, lambda: None, name="t").result(timeout=5)
    registry.issue_task("/a", [python], lambda: None, name="t").result(timeout=5)
    assert len(loader.loaded["/a"]) == 1

    registry.issue_task("/a", [python, typescript], lambda: None, name="t").result(timeout=5)
    assert len(loader.loaded["/a"]) == 2
    assert _wait_until(lambda: loader.loaded["/a"][0].shutdown.called)


def test_failed_loading_is_reported_and_retried(registries: list[WorkspaceProjectRegistry], loader: _Loader) -> None:
    registry = _registry(registries, loader)
    loader.failing_roots.add("/a")
    with pytest.raises(RuntimeError, match="cannot load /a"):
        registry.issue_task("/a", None, lambda: None, name="t").result(timeout=5)

    loader.failing_roots.clear()
    registry.issue_task("/a", None, lambda: None, name="t").result(timeout=5)
    assert len(loader.loaded["/a"]) == 1


def test_shutdown_shuts_down_all_projects(loader: _Loader) -> None:
    registry = WorkspaceProjectRegistry(loader)
    for root in ["/a", "/b"]:
        registry.issue_task(root, None, lambda: None, name="t").result(timeout=5)

    registry.shutdown()

    for root in ["/a", "/b"]:
        loader.loaded[root][0].shutdown.assert_called_once()


def test_at_least_one_project_must_be_allowed(loader: _Loader) -> None:
    with pytest.raises(ValueError):
        WorkspaceProjectRegistry(loader, max_projects=0)
