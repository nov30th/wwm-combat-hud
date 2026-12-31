"""Package the program into one file:  python build.py  ->  dist/wwm-hud-<version>.exe"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from wwmhud import __author__, __version__  # noqa: E402

UNUSED = [
    "tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "PySide6.QtNetwork", "PySide6.QtQml",
    "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtSvg", "PySide6.QtOpenGL", "PySide6.QtDBus",
]



def properties() -> str:
    """What Windows shows under Properties, Details."""
    numbers = tuple(int(n) for n in __version__.split(".")) + (0,)
    texts = {"FileDescription": "燕云悬浮窗", "ProductName": "燕云悬浮窗", "CompanyName": __author__, "LegalCopyright": f"作者 {__author__}",
             "FileVersion": __version__, "ProductVersion": __version__, "OriginalFilename": f"wwm-hud-{__version__}.exe", "InternalName": "wwm-hud"}
    return f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=0x3F, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[StringFileInfo([StringTable('080404B0', [{', '.join(f'StringStruct({k!r}, {v!r})' for k, v in texts.items())}])]),
        VarFileInfo([VarStruct('Translation', [2052, 1200])])])
"""


if __name__ == "__main__":
    details = ROOT / "build" / "properties.txt"
    details.parent.mkdir(exist_ok=True)
    details.write_text(properties(), encoding="utf-8")
    command = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onefile", "--name", f"wwm-hud-{__version__}",
        "--distpath", str(ROOT / "build" / "out"), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build"),
        "--add-data", f"{ROOT / 'assets'};assets", "--version-file", str(details),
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
    shutil.copy(ROOT / "docs" / "manual.md", dist / "使用说明.md")
    print(f"done: {target}  ({target.stat().st_size / 1e6:.0f} MB)")
