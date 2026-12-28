"""Package the program into one file:  python build.py  ->  dist/wwm-hud-<version>.exe"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from wwmhud import __version__  # noqa: E402

UNUSED = [
    "tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "PySide6.QtNetwork", "PySide6.QtQml",
    "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtSvg", "PySide6.QtOpenGL", "PySide6.QtDBus",
]

if __name__ == "__main__":
    command = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onefile", "--name", f"wwm-hud-{__version__}",
        "--distpath", str(ROOT / "build" / "out"), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build"),
        "--add-data", f"{ROOT / 'assets'};assets",
        "--collect-data", "rapidocr", "--collect-binaries", "windows_capture", "--hidden-import", "windows_capture",
        *[a for m in UNUSED for a in ("--exclude-module", m)],
        str(ROOT / "run.py"),
    ]
    subprocess.run(command, check=True)
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    built = ROOT / "build" / "out" / f"wwm-hud-{__version__}.exe"
    target = dist / built.name
    shutil.copy2(built, target)                      # the version is in the name, so a running older copy is never in the way
    shutil.copy(ROOT / "README.md", dist / "使用说明.md")
    print(f"done: {target}  ({target.stat().st_size / 1e6:.0f} MB)")
