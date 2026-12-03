import time
from unittest.mock import MagicMock

import pytest

from serena.project import Project
from serena.task_executor import TaskExecutor
from serena.workspace_projects import WorkspaceProjectRegistry


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr("serena.workspace_projects.time.time", clock)
    return clock


@pytest.fixture
def task_executor() -> TaskExecutor:
    return TaskExecutor("test")


def _project() -> MagicMock:
    return MagicMock(spec=Project)


def test_idle_projects_are_shut_down(clock: _Clock, task_executor: TaskExecutor) -> None:
    registry = WorkspaceProjectRegistry(task_executor, idle_ttl_seconds=100)
    idle, used = _project(), _project()
    registry.add("/idle", idle)
    registry.add("/used", used)

    clock.now += 60
    assert registry.get("/used") is used
    clock.now += 60

    # the requested project is retained, the one idle for longer than the TTL is shut down
    assert registry.get("/used") is used
    assert registry.get("/idle") is None
    idle.shutdown.assert_called_once()
    used.shutdown.assert_not_called()


def test_least_recently_used_project_is_shut_down_beyond_limit(clock: _Clock, task_executor: TaskExecutor) -> None:
    registry = WorkspaceProjectRegistry(task_executor, max_projects=2)
    a, b, c = _project(), _project(), _project()
    registry.add("/a", a)
    registry.add("/b", b)
    registry.get("/a")

    registry.add("/c", c)

    assert registry.get("/b") is None
    b.shutdown.assert_called_once()
    assert registry.get("/a") is a
    assert registry.get("/c") is c


def test_replacing_and_shutting_down_projects(clock: _Clock, task_executor: TaskExecutor) -> None:
    registry = WorkspaceProjectRegistry(task_executor)
    old, new = _project(), _project()
    registry.add("/p", old)

    registry.add("/p", new)
    old.shutdown.assert_called_once()
    assert registry.get("/p") is new

    registry.shutdown()
    new.shutdown.assert_called_once()
    assert registry.get("/p") is None


def test_idle_projects_are_shut_down_without_further_requests(clock: _Clock, task_executor: TaskExecutor) -> None:
    registry = WorkspaceProjectRegistry(task_executor, idle_ttl_seconds=100, eviction_check_interval_seconds=0.01)
    project = _project()
    task_executor.execute_task(lambda: registry.add("/p", project))

    clock.now += 101
    deadline = time.monotonic() + 5
    while not project.shutdown.called and time.monotonic() < deadline:
        time.sleep(0.01)

    project.shutdown.assert_called_once()
    registry.shutdown()


def test_at_least_one_project_must_be_allowed(task_executor: TaskExecutor) -> None:
    with pytest.raises(ValueError):
        WorkspaceProjectRegistry(task_executor, max_projects=0)
