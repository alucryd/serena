"""
Tools which provide access to Serena's functionality through Python code execution
"""
# SPDX-License-Identifier: GPL-3.0-or-later

from collections.abc import Callable
from typing import Any

from sensai.util.string import dict_string

from serena.task_executor import TaskExecutor
from serena.tools import ToolMarkerCanEdit
from serena.tools.tools_base import Tool, ToolMarkerBeta, ToolMarkerDoesNotRequireActiveProject, ToolMarkerOptional
from solidlsp.ls_config import LanguageServerRegistry


class SerenaReplTool(Tool, ToolMarkerOptional, ToolMarkerBeta, ToolMarkerCanEdit, ToolMarkerDoesNotRequireActiveProject):
    """
    Executes Python code which accesses Serena's functionality programmatically.
    """

    def get_apply_docstring(self) -> str:
        docs = self.get_apply_docstring_from_cls()
        # the facades can only change upon project activation
        if self.agent.is_single_project() or not self.agent.get_context().project_activation:
            docs += "\n\nAvailable facades:\n" + self.agent.get_repl().entrypoint.overview()
        else:
            docs += "\n\nAvailable facades are provided at project activation and by `s.overview()`"
        return docs

    def _format_tool_params(self, params: dict) -> str:
        code = params.pop("code", "")
        return dict_string(params) + "\n" + code

    def apply(self, session: str, code: str, project_root: str | None = None, language_servers: list[str] | None = None) -> str:
        """
        Executes the given Python code in a REPL, which provides access to all of Serena's functionality
        (symbol & reference search, file overviews, editing, refactoring, inspections, etc.).

        Serena's functionality is provided through an object `s`.
        The functionality is organised in facades, which are attributes of `s`.

        Documentation: Use `s.info("<facade>")` when you will use a facade's functionality (it documents all common
        operations at once) and `s.info("<facade>.<method>")` for a single or a rarely needed operation. Several items
        can be requested in one call, e.g. `s.info("lsp", "edit.replace_content")`.
        `s.info("<facade>")` documents the facade's operations only, not their result types. The facade listing
        provides result types (`method -> Type`); request their documentation via `s.info("<Type>")`, which
        includes the types they contain, ONLY if you intend to process results in code (filter, aggregate, chain
        calls).

        The code is executed like a notebook cell: if its last statement is an expression, the expression's value is
        the result. Results of facade methods are rendered in a form optimised for you; lists are rendered element-wise,
        strings are passed through unchanged.
        You cannot use `print` or other output functions to return content; only use the last expression to return content.

        Output size: methods with a `max_answer_chars` parameter limit the size of the rendered result (-1 uses the
        configured default). If the limit is exceeded, a shortened result (or no content) is rendered instead;
        adjust the limit only if there is no other way to obtain the content required for the task (e.g. by
        narrowing the query or processing the result in code and returning only what is needed).

        Persistence: variables, functions and classes defined at the top level of your code persist across calls
        within your session (like the cells of a notebook), so you can reuse results and define helper functions once.
        `s.vars()` lists the persisted items, `s.clear()` removes them. Do not store facades (`s.<facade>`) in
        variables; access them via `s` at call time. Do not keep large results longer than needed.

        :param session: your Serena session id, as provided in Serena's instructions (call `initial_instructions` if you do not have one)
        :param code: the Python code to execute
        :param project_root: the root directory of the project to operate on instead of the active project.
            Pass it with every call if you work on a repository (or worktree) other than the active project;
            the project is neither activated nor registered.
        :param language_servers: the language servers to use for `project_root` (e.g. `["python", "typescript"]`).
            If omitted, those used in previous calls for `project_root` or, initially, those of the project's Serena
            configuration or the automatically determined main language are used.
        :return: the representation of the returned value, or the error if execution failed
        """
        # NOTE: Parameter `session` cannot be called `session_id` because of a bug in the Claude Desktop client.
        # (`project_root` and `language_servers` are applied by `_issue_task`)
        # shortcut: the REPL's API scope stems from the active project (e.g. `read_only` and `excluded_apis` of `project_root`'s
        #   configuration are not applied); rebuild the REPL per project if this matters
        return self.agent.get_repl().execute(code, self.agent.get_session(session))

    def _issue_task(self, task: Callable[[], str], timeout: float, tool_params: dict[str, Any]) -> TaskExecutor.Task[str]:
        project_root = tool_params.get("project_root")
        if project_root is None:
            return super()._issue_task(task, timeout, tool_params)

        # execute in the context of the given project
        language_servers = tool_params.get("language_servers")
        ls_ids = None
        if language_servers is not None:
            ls_ids = [LanguageServerRegistry.get_instance().resolve(key.lower()) for key in language_servers]
        return self.agent.issue_workspace_project_task(project_root, ls_ids, task, name=self.__class__.__name__, timeout=timeout)
