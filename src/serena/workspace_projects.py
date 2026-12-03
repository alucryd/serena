# SPDX-License-Identifier: GPL-3.0-or-later
"""
Projects which are used by root directory, without being registered or activated.
"""

import logging
import threading
import time
from collections import OrderedDict

from serena.project import Project
from serena.task_executor import TaskExecutor

log = logging.getLogger(__name__)


class WorkspaceProjectRegistry:
    """
    Holds the loaded workspace projects (i.e. projects used by root directory) of an agent, shutting down (and thereby
    releasing the language servers of) projects which have been idle for too long as well as the least recently used ones
    if their number exceeds the limit (the set of roots being supplied by clients, it is not controlled).
    Eviction takes place whenever a project is requested or added as well as periodically (once a project has been added).
    All methods except `shutdown` must be called from within the given task executor, in which periodic eviction is
    executed as well.
    """

    def __init__(
        self,
        task_executor: TaskExecutor,
        max_projects: int = 10,
        idle_ttl_seconds: float = 3600,
        eviction_check_interval_seconds: float = 60,
    ) -> None:
        """
        :param task_executor: the executor in which the registry is used and in which periodic eviction is executed
        :param max_projects: the maximum number of projects to keep loaded
        :param idle_ttl_seconds: the time after which an idle project is shut down
        :param eviction_check_interval_seconds: the interval at which idle projects are checked for periodically
        """
        if max_projects < 1:
            raise ValueError(f"The maximum number of workspace projects must be at least 1, got {max_projects}")
        self._task_executor = task_executor
        self._max_projects = max_projects
        self._idle_ttl_seconds = idle_ttl_seconds
        self._eviction_check_interval_seconds = eviction_check_interval_seconds
        self._projects: OrderedDict[str, Project] = OrderedDict()
        self._last_access_times: dict[str, float] = {}
        self._stop_event = threading.Event()
        self._eviction_thread: threading.Thread | None = None

    def get(self, project_root: str) -> Project | None:
        """
        :param project_root: the project's (resolved) root directory
        :return: the loaded project, or None if it is not loaded
        """
        project = self._projects.get(project_root)
        if project is not None:
            self._touch(project_root)
        self._evict_idle_projects()
        return project

    def add(self, project_root: str, project: Project) -> None:
        """
        Adds the given project, replacing (and shutting down) a project previously loaded for the same root.

        :param project_root: the project's (resolved) root directory
        :param project: the loaded project
        """
        self.remove(project_root)
        self._projects[project_root] = project
        self._touch(project_root)
        log.info("Loaded workspace project at %s (%d projects)", project_root, len(self._projects))
        while len(self._projects) > self._max_projects:
            self._shut_down(next(iter(self._projects)), reason="project limit")
        if self._eviction_thread is None:
            self._eviction_thread = threading.Thread(target=self._schedule_evictions, name="WorkspaceProjectEviction", daemon=True)
            self._eviction_thread.start()

    def remove(self, project_root: str) -> None:
        """
        Shuts down and removes the project for the given root (if it is loaded).

        :param project_root: the project's (resolved) root directory
        """
        if project_root in self._projects:
            self._shut_down(project_root, reason="removal")

    def shutdown(self, timeout: float = 2.0) -> None:
        """
        Stops periodic eviction and shuts down all projects.

        :param timeout: the timeout per project, in seconds
        """
        self._stop_event.set()
        for project_root in list(self._projects):
            self._shut_down(project_root, reason="registry shutdown", timeout=timeout)

    def _touch(self, project_root: str) -> None:
        self._projects.move_to_end(project_root)
        self._last_access_times[project_root] = time.time()

    def _schedule_evictions(self) -> None:
        while not self._stop_event.wait(self._eviction_check_interval_seconds):
            self._task_executor.issue_task(self._evict_idle_projects, name="EvictIdleWorkspaceProjects", logged=False)

    def _evict_idle_projects(self) -> None:
        # projects are ordered by last access, so the idle ones are at the front
        now = time.time()
        while self._projects:
            oldest_root = next(iter(self._projects))
            if now - self._last_access_times[oldest_root] <= self._idle_ttl_seconds:
                break
            self._shut_down(oldest_root, reason="idle")

    def _shut_down(self, project_root: str, reason: str, timeout: float = 2.0) -> None:
        project = self._projects.pop(project_root)
        del self._last_access_times[project_root]
        log.info("Shutting down workspace project at %s (%s)", project_root, reason)
        project.shutdown(timeout=timeout)
