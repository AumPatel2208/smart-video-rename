"""Stage the pinned arm64 bottle alongside the frozen worker."""
import platform
import shutil
import subprocess
from pathlib import Path


def stage(engine):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        return
    from PIL import Image

    source = Path("/opt/homebrew/Cellar/llama.cpp/6780")
    runtime = engine / "llama-6780"
    for folder in ("bin", "lib"):
        (runtime / folder).mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "LICENSE", runtime)
    for library in (source / "lib").glob("*.dylib"):
        shutil.copy2(library, runtime / "lib")
    server = runtime / "bin/llama-server"
    shutil.copy2(source / "bin/llama-server", server)
    version = subprocess.check_output([server, "--version"], stderr=subprocess.STDOUT)
    if b"6780 (b22572e9)" not in version:
        raise RuntimeError("Wrong llama.cpp build")
    for binary in [server, *(runtime / "lib").glob("*.dylib")]:
        subprocess.run(["codesign", "--verify", binary], check=True)
    with Image.open(Path(__file__).parent / "public/sample.png") as sample:
        sample.crop((512, 0, 1024, 1024)).convert("RGB").resize((320, 640)).save(runtime / "surf.jpg")


if __name__ == "__main__":
    stage(Path(__file__).parent / "src-tauri/binaries/worker")
