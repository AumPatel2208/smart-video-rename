"""One JSON request per process. Output is newline-delimited events."""

import base64, json, os, re, shutil, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
import desktop_engine as engine
import video_rename as vr
import vision

SERVICE = "com.smartvideorename.desktop"
lock = threading.Lock()
usage = threading.local()


def send(**fields):
    with lock:
        print(json.dumps(fields), flush=True)


def progress(message):
    send(progress=message)


def legacy_keys():
    base = {
        "darwin": Path.home() / "Library/Application Support",
        "win32": Path(os.getenv("APPDATA", str(Path.home()))),
    }.get(sys.platform, Path.home() / ".config")
    file = base / "SmartVideoRename/settings.json"
    try:
        return json.loads(file.read_text()).get("api_keys", []) if file.exists() else []
    except (ValueError, OSError):
        return []


def credentials(job, root):
    path = root / "accounts.json"
    accounts = json.loads(path.read_text()) if path.exists() else {}
    action = job["action"]
    if action == "accounts":
        return dict(accounts=accounts, legacy=len(legacy_keys()))
    import keyring

    uid = None if "legacy" in job else job.get("uid")
    if action == "forget":
        keyring.delete_password(SERVICE, uid)
        accounts.pop(uid, None)
        engine.atomic(path, accounts)
        return accounts
    key = job.get("key") or (keyring.get_password(SERVICE, uid) if uid else None)
    if action == "connect" and "legacy" in job:
        key = legacy_keys()[job["legacy"]]
    engine.check(key, "Enter your API key or choose a saved key.")
    if action == "analyse":
        return key
    try:
        models = vr.model_options_from_models(
            vr.genai.Client(api_key=key).models.list(config={"page_size": 1000})
        )
    except Exception as e:
        raise ValueError(api_error(e)) from None
    models = {
        code: label
        for code, label in models.items()
        if not any(
            part in code.lower()
            for part in (
                "-tts",
                "-image",
                "-audio",
                "-live",
                "-robotics",
                "-computer-use",
            )
        )
    }
    engine.check(models, "No supported models available for this key.")
    if job.get("remember") and not uid:
        uid = uuid4().hex
        try:
            keyring.set_password(SERVICE, uid, key)
        except Exception:
            raise ValueError(
                "Unlock your system keychain or uncheck Remember and try again."
            ) from None
        accounts[uid] = "Key ending " + key[-4:]
        engine.atomic(path, accounts)
    return dict(models=models, uid=uid, accounts=accounts)


def api_error(e):
    msg = str(e)
    if "429" in msg:
        return "Quota reached. Check billing or retry later."
    if any(s in msg for s in ("400", "401", "403", "API_KEY")):
        return "Check your key, project permissions and model access."
    if "404" in msg:
        return "Model unavailable. Refresh your models."
    return "Google could not complete the request. Check your connection and retry."


def scan(job, stopped):
    folder = Path(job["folder"]).resolve(strict=True)
    exts = {
        "." + ext.lower().strip(".")
        for ext in re.split("[, ]+", job["extensions"])
        if ext
    }
    clips = []
    skipped = []
    for p in sorted(folder.iterdir()):
        if stopped():
            break
        if p.name.startswith(".") or p.is_dir():
            continue
        if p.is_symlink() or p.suffix.lower() not in exts or not p.is_file():
            skipped.append(p.name)
            continue
        progress("Reading " + p.name)
        try:
            probe = json.loads(
                subprocess.check_output(
                    [
                        vr._ffmpeg_bin("ffprobe"),
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration:stream=codec_type",
                        "-of",
                        "json",
                        str(p),
                    ],
                    stderr=subprocess.DEVNULL,
                )
            )
            streams = [s["codec_type"] for s in probe["streams"]]
            if "video" not in streams:
                raise ValueError()
            image = subprocess.check_output(
                [
                    vr._ffmpeg_bin("ffmpeg"),
                    "-v",
                    "error",
                    "-i",
                    str(p),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=400:-2",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-",
                ],
                stderr=subprocess.DEVNULL,
            )
            clips.append(
                dict(
                    path=str(p),
                    name=p.name,
                    stamp=engine.stamp(p),
                    size=p.stat().st_size,
                    duration=float(probe["format"]["duration"]),
                    audio="audio" in streams,
                    image="data:image/jpeg;base64," + base64.b64encode(image).decode(),
                )
            )
        except (subprocess.CalledProcessError, KeyError, ValueError):
            skipped.append(p.name)
    return dict(folder=str(folder), clips=clips, skipped=skipped)


def analyse(job, key, stopped):
    pending = iter(job["rows"])
    results = []

    def track(info):
        usage.tokens = getattr(info, "total_token_count", None)

    vr._on_usage = track

    def log(message):
        s = str(message).strip()
        if s.startswith(
            (
                "Creating 360",
                "Analyzing",
                "Extracting",
                "Transcribing",
                "Model overloaded",
            )
        ):
            progress(s)
        if s.startswith(("Error analyzing", "Error: Failed")):
            if job["model"] in vision.MODELS and s.startswith("Error analyzing"):
                usage.error = (
                    s.split(": ", 1)[-1]
                    if "HTTP " in s or "Could not reach" in s
                    else "Check frames and model output."
                )
                return
            usage.error = (
                api_error(s)
                if "analyzing" in s
                else "Could not create a preview video."
            )

    vr._log = log

    def work():
        client = key if job["model"] in vision.MODELS else vr.genai.Client(api_key=key)
        while not stopped():
            row = next(pending, None)
            if not row:
                break
            p = Path(row["path"])
            progress("Analysing " + p.name)
            usage.tokens = None
            usage.error = "Check the video format and model."
            try:
                if engine.stamp(p) != row["stamp"]:
                    raise ValueError()
                entry = vr.process_single_video(
                    p,
                    p.parent,
                    client,
                    True,
                    float(job["proxy"]),
                    job["slate"],
                    model=job["model"],
                    include_speech=False,
                )
                result = dict(
                    path=str(p),
                    tokens=usage.tokens,
                    meta=entry.new_metadata.model_dump() if entry else None,
                    error=None if entry else usage.error,
                )
            except Exception:
                result = dict(path=str(p), error="Check the file and retry.")
            results.append(result)
            progress(f"{len(results)} of {len(job['rows'])} finished")

    workers = min(16, max(1, int(job["workers"])), len(job["rows"]))
    if job["model"] in vision.LOCAL:
        workers = 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda _: work(), range(workers)))
    return results


def run(job, root, stopped):
    backups = root / "Backups"
    action = job["action"]
    vr._ensure_bundled_ffmpeg_on_path()
    vr._log = lambda *args: None
    if action in ("accounts", "connect", "forget"):
        return credentials(job, root)
    if action == "probe":
        return vision.infer(vision.SMOL, [job["image"]], "", False, job["runtime"])
    if action == "scan":
        return scan(job, stopped)
    if action == "analyse":
        engine.preflight(job, [Path(r["path"]) for r in job["rows"]])
        model = job["model"]
        if model in vision.LOCAL:
            return analyse(job, job.get("runtime"), stopped)
        if model in vision.KEYS:
            engine.check(job.get("providerKey"), "Enter the provider API key.")
            return analyse(job, job["providerKey"], stopped)
        engine.check(
            model.startswith(("gemini-", "gemma-")), "Choose a supported model."
        )
        return analyse(job, credentials(job, root), stopped)
    if action == "save":
        return engine.save(job, backups, progress, stopped)
    if action in ("restore", "preview"):
        return engine.restore(job, progress, stopped)
    if action == "history":
        records = []
        for file in sorted(backups.glob("*.json"), reverse=True):
            try:
                data = json.loads(file.read_text(encoding="utf8"))
                records.append(
                    dict(
                        path=str(file),
                        date=data["created_at"],
                        folder=data["source_directory"],
                        mode=data["mode"],
                        count=sum(i["state"] == "saved" for i in data["items"]),
                        total=len(data["items"]),
                    )
                )
            except (ValueError, KeyError, OSError, TypeError):
                records.append(
                    dict(path=str(file), folder=file.name, mode="Unreadable")
                )
        return records
    if action == "export":
        for name in job["paths"]:
            file = Path(name)
            engine.check(
                file.parent == backups
                and not file.is_symlink()
                and file.suffix == ".json",
                "Invalid history entry.",
            )
            with file.open("rb") as a, (Path(job["dest"]) / file.name).open("xb") as b:
                shutil.copyfileobj(a, b)
        return len(job["paths"])
    raise ValueError("Unknown operation.")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    request = {}
    cancel = root / "stop"
    try:
        request = json.loads(sys.stdin.buffer.read())
        send(result=run(request, root, cancel.exists))
    except Exception as exc:
        message = (
            str(exc)
            if isinstance(exc, (ValueError, OSError))
            else "Could not complete this operation. Check files and permissions."
        )
        for field in ("key", "providerKey"):
            if request.get(field):
                message = message.replace(request[field], "••••")
        send(error=message)
