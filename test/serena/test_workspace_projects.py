"""
Tests for operating on a project given by its root directory through the REPL, which allows a single agent to serve
several clients working on different repositories.
"""

import threading

import pytest

from serena.agent import SerenaAgent
from serena.config.context_mode import SerenaAgentContext
from serena.config.serena_config import AgentInterface, SerenaConfig
from serena.tools import SerenaReplTool
from solidlsp.ls_config import LanguageServerId
from test.conftest import get_repo_path, language_server_tests_enabled
from test.serena.test_serena_agent import serena_config  # noqa: F401  (fixture)


@pytest.mark.python
@pytest.mark.skipif(not language_server_tests_enabled(LanguageServerId.PYTHON), reason="python tests are disabled in this environment")
def test_repl_operates_on_given_project_root(serena_config: SerenaConfig) -> None:  # noqa: F811
    serena_config.agent_interface = AgentInterface.REPL
    agent = SerenaAgent(project="test_repo_typescript", serena_config=serena_config)
    agent.execute_task(lambda: None)
    try:
        tool = agent.get_tool(SerenaReplTool)
        session_id = agent.create_session().session_id
        python_root = str(get_repo_path(LanguageServerId.PYTHON))
        code = 'result = s.lsp.find_symbol("create_user")\n[s.name for s in result.symbols]'

        def apply(**kwargs) -> str:
            return tool.apply_ex(catch_exceptions=False, session=session_id, **kwargs)

        # symbols are found in the given project, repeatedly (reusing the loaded project)
        for _ in range(2):
            assert apply(code=code, project_root=python_root, language_servers=["python"]) == "create_user"

        # calls without a project root use the active project, even while the given project is busy
        release = threading.Event()
        busy_task = agent.issue_workspace_project_task(python_root, None, lambda: release.wait(10), name="busy")
        try:
            assert "test_repo_typescript" in apply(code="s.cfg.get_current_config()")
        finally:
            release.set()
            busy_task.result(timeout=10)
    finally:
        agent.on_shutdown(timeout=5)


def test_multi_agent_context_disables_project_activation(serena_config: SerenaConfig) -> None:  # noqa: F811
    serena_config.agent_interface = AgentInterface.REPL
    agent = SerenaAgent(serena_config=serena_config, context=SerenaAgentContext.from_name("multi-agent"))
    agent.execute_task(lambda: None)
    try:
        exposed = {tool.get_name() for tool in agent.get_exposed_tool_instances()}
        assert exposed == {"serena_repl", "initial_instructions"}

        # the facades cannot change, so they are listed in the tool description
        assert "s.lsp:" in agent.get_tool(SerenaReplTool).get_apply_docstring()

        # an operation requiring a project points to the project root parameter
        result = agent.get_tool(SerenaReplTool).apply_ex(session=agent.create_session().session_id, code='s.lsp.find_symbol("x")')
        assert "project_root" in result
    finally:
        agent.on_shutdown(timeout=5)
