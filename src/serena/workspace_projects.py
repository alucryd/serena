# SPDX-License-Identifier: GPL-3.0-or-later
"""
Projects which are used by root directory, without being registered or activated.
"""

import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from serena.project import Project
from serena.task_executor import TaskExecutor
from solidlsp.ls_config import LanguageServerIdLike

log = logging.getLogger(__name__)

T = TypeVar("T")

WorkspaceProjectLoader = Callable[[str, list[LanguageServerIdLike] | None], Project]
"""
loads the project at the given root directory, starting the given language servers (None: those of the project's
configuration or, if there is none, the automatically determined ones)
"""


class WorkspaceProjectRegistry:
    """
    Holds the workspace projects of an agent (i.e. projects used by root directory, without being registered or activated)
    and executes tasks in their context.

    Each project has its own task executor: tasks for the same project are executed one after another, while tasks for
    different projects are executed concurrently. Within a task, the project is the thread's current project
    (see `get_current_project`).

    Projects which have been idle for too long are shut down (releasing their language servers) periodically, as are the
    least recently used ones if their number exceeds the limit (the set of roots being supplied by clients, it is not
    controlled). A project is shut down by its task executor, i.e. after all tasks issued before.
    """

    class _Entry:
        """
        A project's slot in the registry; the project is loaded by the first task of the entry's executor.
        """

        def __init__(self, project_root: str, language_servers: list[LanguageServerIdLike] | None) -> None:
            self.project_root = project_root
            self.language_servers = language_servers
            self.executor = TaskExecutor(f"WorkspaceProject[{os.path.basename(project_root)}]")
            self.project: Project | None = None
            self.load_error: Exception | None = None
            self.last_access_time = time.time()

    def __init__(
        self,
        loader: WorkspaceProjectLoader,
        max_projects: int = 10,
        idle_ttl_seconds: float = 3600,
        eviction_check_interval_seconds: float = 60,
    ) -> None:
        """
        :param loader: the function with which to load projects
        :param max_projects: the maximum number of projects to keep loaded
        :param idle_ttl_seconds: the time after which an idle project is shut down
        :param eviction_check_interval_seconds: the interval at which idle projects are checked for periodically
        """
        if max_projects < 1:
            raise ValueError(f"The maximum number of workspace projects must be at least 1, got {max_projects}")
        self._loader = loader
        self._max_projects = max_projects
        self._idle_ttl_seconds = idle_ttl_seconds
        self._eviction_check_interval_seconds = eviction_check_interval_seconds
        self._entries: OrderedDict[str, WorkspaceProjectRegistry._Entry] = OrderedDict()
        self._retired_entries: list[WorkspaceProjectRegistry._Entry] = []
        """
        the entries whose executors may still be shutting down their projects
        """
        self._lock = threading.Lock()
        self._thread_state = threading.local()
        self._stop_event = threading.Event()
        self._eviction_thread: threading.Thread | None = None

    def get_current_project(self) -> Project | None:
        """
        :return: the project in whose context the current thread executes (None if it does not execute a task of this
            registry)
        """
        return getattr(self._thread_state, "project", None)

    @contextmanager
    def current_project_context(self, project: Project) -> Iterator[None]:
        """
        Context manager for temporarily changing the current thread's project.

        :param project: the project
        """
        original_project = self.get_current_project()
        self._thread_state.project = project
        try:
            yield
        finally:
            self._thread_state.project = original_project

    def issue_task(
        self,
        project_root: str,
        language_servers: list[LanguageServerIdLike] | None,
        task: Callable[[], T],
        name: str,
        timeout: float | None = None,
    ) -> TaskExecutor.Task[T]:
        """
        Issues a task for execution in the context of the project at the given root, loading the project if necessary.

        :param project_root: the project's root directory
        :param language_servers: the language servers to use; if None, those with which the project was loaded or,
            if it is not loaded, those of the project's configuration or the automatically determined ones.
            If they differ from those with which the project was loaded, the project is reloaded.
        :param task: the task
        :param name: the task's name (for logging purposes)
        :param timeout: the maximum time for the task's execution in seconds, or None for no limit
        :return: the task object, through which the task's result can be accessed
        """
        project_root = os.path.realpath(project_root)
        with self._lock:
            self._evict_idle_projects()

            # find the project's entry, discarding it if other language servers are requested
            entry = self._entries.get(project_root)
            if entry is not None and language_servers is not None:
                if entry.language_servers is None or set(language_servers) != set(entry.language_servers):
                    self._retire(entry, reason="other language servers requested")
                    entry = None

            # create an entry whose first task loads the project
            if entry is None:
                new_entry = self._Entry(project_root, language_servers)
                new_entry.executor.issue_task(lambda: self._load(new_entry), name=f"LoadWorkspaceProject[{project_root}]")
                self._entries[project_root] = new_entry
                log.info("Added workspace project at %s (%d projects)", project_root, len(self._entries))
                while len(self._entries) > self._max_projects:
                    self._retire(next(iter(self._entries.values())), reason="project limit")
                self._start_eviction_thread()
                entry = new_entry

            self._entries.move_to_end(project_root)
            entry.last_access_time = time.time()
            current_entry = entry
            return entry.executor.issue_task(lambda: self._execute(current_entry, task), name=name, timeout=timeout)

    def shutdown(self, timeout: float = 2.0) -> None:
        """
        Stops periodic eviction and shuts down all projects, waiting for the shutdowns to complete.

        :param timeout: the timeout per project, in seconds
        """
        self._stop_event.set()
        with self._lock:
            for entry in list(self._entries.values()):
                self._retire(entry, reason="registry shutdown", timeout=timeout)
            retired_entries = self._retired_entries
            self._retired_entries = []
        for entry in retired_entries:
            entry.executor.join(timeout=timeout)

    def _load(self, entry: _Entry) -> None:
        try:
            entry.project = self._loader(entry.project_root, entry.language_servers)
        except Exception as e:
            entry.load_error = e
            # discard the entry, such that the next request retries
            with self._lock:
                if self._entries.get(entry.project_root) is entry:
                    self._retire(entry, reason="loading failed")
            raise

    def _execute(self, entry: _Entry, task: Callable[[], T]) -> T:
        if entry.project is None:
            raise RuntimeError(f"The project at {entry.project_root} could not be loaded: {entry.load_error}")
        with self.current_project_context(entry.project):
            return task()

    def _start_eviction_thread(self) -> None:
        if self._eviction_thread is None:
            self._eviction_thread = threading.Thread(target=self._evict_periodically, name="WorkspaceProjectEviction", daemon=True)
            self._eviction_thread.start()

    def _evict_periodically(self) -> None:
        while not self._stop_event.wait(self._eviction_check_interval_seconds):
            with self._lock:
                self._evict_idle_projects()

    def _evict_idle_projects(self) -> None:
        # entries are ordered by last access, so the idle ones are at the front
        now = time.time()
        while self._entries:
            oldest = next(iter(self._entries.values()))
            if now - oldest.last_access_time <= self._idle_ttl_seconds:
                break
            self._retire(oldest, reason="idle")

    def _retire(self, entry: _Entry, reason: str, timeout: float = 2.0) -> None:
        # removes the entry and lets its executor shut down the project after all previously issued tasks;
        # requires the lock
        del self._entries[entry.project_root]
        log.info("Shutting down workspace project at %s (%s)", entry.project_root, reason)

        def shut_down() -> None:
            if entry.project is not None:
                entry.project.shutdown(timeout=timeout)

        entry.executor.issue_task(shut_down, name=f"ShutDownWorkspaceProject[{entry.project_root}]")
        entry.executor.stop()
        self._retired_entries = [e for e in self._retired_entries if not e.executor.is_stopped()]
        self._retired_entries.append(entry)
