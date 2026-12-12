import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# El motor original importaba PySimpleGUI (tkinter). En CI/servidores sin tkinter se usa un stub.
try:  # pragma: no cover - depende del entorno
    import PySimpleGUI  # noqa: F401
except Exception:  # noqa: BLE001
    stub = types.ModuleType("PySimpleGUI")
    stub.Popup = lambda *a, **k: None
    for _n in ("SetOptions", "PopupGetFile", "theme", "Text", "Button", "Window"):
        setattr(stub, _n, lambda *a, **k: None)
    sys.modules["PySimpleGUI"] = stub
