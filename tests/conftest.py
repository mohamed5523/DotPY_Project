"""Shared setup for every test in this folder.

The project has 3 Python services, each in its own folder (backend, mcp_server, rag).
Their files import each other by name (for example `import rag`), so we add those
folders to Python's search path. Then a test can write `import server` or `import rag`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

for folder in ["backend", "mcp_server", "rag"]:
    sys.path.insert(0, str(PROJECT_ROOT / folder))
