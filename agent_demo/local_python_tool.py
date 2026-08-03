# file: tools/local_python_tool.py

import contextlib
import io
import traceback
from typing import Optional

from langchain.tools import BaseTool  # assuming this import works in your version


class LocalPythonShellTool(BaseTool):
    """A tool to execute arbitrary python code and return stdout or error."""

    name: str = "local_python_shell"
    description: str = (
        "Executes a snippet of Python code in a local sandbox and returns its stdout or error. "
        "Use this when you want to run custom python commands. Available common libraries may "
        "include numpy, pandas, scipy, rdkit, sklearn, matplotlib, and PIL/Pillow."
    )
    # You can optionally define args_schema if you want typed args, but for simplicity we accept a single string
    return_direct: bool = True  # indicates the result is returned directly

    def _run(self, code: str, run_manager: Optional = None) -> str:
        """
        Execute the code string and return the output or error message.
        Args:
            code: Python code to execute.
            run_manager: ignored for now.
        Returns:
            stdout output or traceback string if error.
        """
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(
                    code, {}
                )  # Note: using empty globals for basic sandbox; you may tighten further
            output = buf.getvalue()
            if output.strip() == "":
                return "Execution complete — no output."
            return output
        except Exception:
            tb = traceback.format_exc()
            return f"Error during execution:\n{tb}"

    async def _arun(self, code: str, run_manager: Optional = None) -> str:
        """Async version not supported in this tool."""
        raise NotImplementedError(
            "LocalPythonShellTool does not support async execution."
        )
