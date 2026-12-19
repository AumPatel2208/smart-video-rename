"""Run with the desktop environment on each target platform before tauri build."""

import subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
cmd = [
    sys.executable,
    "-m",
    "PyInstaller",
    "--noconfirm",
    "--onedir",
    "--name",
    "worker",
    "--collect-data",
    "whisper",
    "--copy-metadata",
    "keyring",
    "--collect-submodules",
    "keyring.backends",
    "--distpath",
    str(here / "src-tauri/binaries"),
    "--workpath",
    str(root / "build/pyinstaller"),
    "--specpath",
    str(root / "build"),
]
for name in ("ffmpeg", "ffprobe"):
    binary = root / "bin" / (name + (".exe" if sys.platform == "win32" else ""))
    if not binary.is_file():
        raise SystemExit(f"Missing {binary}")
    cmd += ["--add-binary", f"{binary}:bin"]
subprocess.run(cmd + [str(root / "desktop_worker.py")], check=True, cwd=root)

from package_runtime import stage
stage(here / "src-tauri/binaries/worker")
# Tauri overwrites staged resources on subsequent builds.
for resource in (here / "src-tauri/binaries/worker").rglob("*"):
    if not resource.is_symlink() and resource.is_file():
        resource.chmod(resource.stat().st_mode | 0o200)
