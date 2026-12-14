import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "backend" / "src"))

from graphpilot.api.main import app  # noqa: E402,F401
