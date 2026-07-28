import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import exp.exp_main  # noqa: F401

    print("exp_main_import_ok")
except Exception as exc:
    print("exp_main_import_error", type(exc).__name__, str(exc))
    raise
