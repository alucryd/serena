"""
Tests for operating on a project given by its root directory through the REPL, which allows a single agent to serve
several clients working on different repositories.
"""

import pytest

from serena.agent import SerenaAgent
from serena.config.serena_config import SerenaConfig
from serena.tools import SerenaReplTool
from solidlsp.ls_config import LanguageServerId
from test.conftest import get_repo_path, language_server_tests_enabled
from test.serena.test_serena_agent import serena_config  # noqa: F401  (fixture)


@pytest.mark.python
@pytest.mark.skipif(not language_server_tests_enabled(LanguageServerId.PYTHON), reason="python tests are disabled in this environment")
def test_repl_operates_on_given_project_root(serena_config: SerenaConfig) -> None:  # noqa: F811
    agent = SerenaAgent(project="test_repo_typescript", serena_config=serena_config)
    agent.execute_task(lambda: None)
    try:
        tool = agent.get_tool(SerenaReplTool)
        session_id = agent.create_session().session_id
        python_root = str(get_repo_path(LanguageServerId.PYTHON))
        code = 'result = s.lsp.find_symbol("create_user")\n[s.name for s in result.symbols]'

        # symbols are found in the given project, repeatedly (reusing the loaded project)
        for _ in range(2):
            assert tool.apply(session_id, code, project_root=python_root, language_servers=["python"]) == "create_user"

        # the active project remains in effect for calls without a project root
        assert "test_repo_typescript" in agent.get_current_config_overview()
    finally:
        agent.on_shutdown(timeout=5)
