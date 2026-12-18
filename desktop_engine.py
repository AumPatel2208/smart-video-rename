"""Desktop file operations. CLI backup handling remains separate."""

import json, os, re, shutil, tempfile, uuid, subprocess
from datetime import datetime, timezone
from pathlib import Path
import video_rename as vr


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(path):
    stat = path.lstat()
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(temp, path)
        finally:
            f.close()
            temp.unlink(missing_ok=True)


def folder(job):
    source = Path(job["folder"]).resolve(strict=True)
    mode = job["mode"]
    check(mode in ("copy", "link", "rename", "move"), "Choose a save mode.")
    if mode == "rename":
        return source
    dest = Path(job["dest"] or source / "Renamed").resolve()
    check(dest != source, "Choose a different destination folder.")
    return dest


def preflight(job, paths):
    dest = folder(job)
    source = Path(job["folder"]).resolve()
    check(paths, "Select at least one video.")
    for p in paths:
        check(
            p.parent == source and p.is_file() and not p.is_symlink(),
            f"Check the original file {p}.",
        )
    parent = dest if dest.exists() else dest.parent
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        if job["mode"] == "link":
            try:
                probe = Path(tmp) / "link"
                probe.symlink_to(paths[0])
                check(probe.samefile(paths[0]), "Cannot follow symbolic links here.")
            except OSError as e:
                raise ValueError(
                    "Cannot create links here. Try a different drive or Save copies. On Windows check Developer Mode or link permissions."
                ) from e
        else:
            sizes = [p.stat().st_size for p in paths]
            need = max(sizes) if job["mode"] == "rename" else sum(sizes)
            check(
                shutil.disk_usage(parent).free > need,
                "Not enough free space. Choose another destination.",
            )
    return dest


def valid_name(name):
    return bool(
        name.strip()
        and not re.search(r'[<>:"/\\|?*\x00-\x1f]|[ .]$', name)
        and not re.match(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", name, re.I)
        and len(name.encode()) < 245
    )


def publish(src, dst, identity, writer, remove):
    """Only unlink the input after a complete, exclusively created output."""
    check(
        not src.is_symlink() and stamp(src) == identity,
        f"{src.name} changed. Scan again.",
    )
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / dst.name
        check(
            writer(str(src), str(staged)),
            f"Could not write metadata to {dst.name}. Try symbolic links.",
        )
        check(
            staged.stat().st_size and vr.get_video_duration(str(staged)) > 0,
            "Output could not be verified.",
        )
        check(stamp(src) == identity, "Original changed during processing.")
        with staged.open("rb+") as output:
            os.fsync(output.fileno())
        if dst == src:
            os.replace(staged, src)
            return
        try:
            os.link(staged, dst)
        except FileExistsError:
            raise
        except OSError:
            # exFAT and some network volumes lack hard links.
            with staged.open("rb") as a, dst.open("xb") as b:
                shutil.copyfileobj(a, b)
                b.flush()
                os.fsync(b.fileno())
        if remove:
            check(stamp(src) == identity, "Original changed. Both files were kept.")
            src.unlink()


def save(job, root, progress, stopped):
    mode = job["mode"]
    check(
        mode not in ("rename", "move") or job.get("confirmed") is True,
        "Confirm changes to originals.",
    )
    rows = job["rows"]
    paths = [Path(row["path"]) for row in rows]
    dest = preflight(job, paths)
    check(len(set(paths)) == len(rows), "Duplicate source.")
    now = datetime.now(timezone.utc)
    batch = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12]
    log = root / (batch + ".json")
    data = dict(
        version=2,
        created_at=now.isoformat(),
        mode=mode,
        source_directory=str(paths[0].parent),
        items=[],
    )
    names = set()
    for row, p in zip(rows, paths):
        meta = vr.VideoMetadata.model_validate(row["meta"])
        check(stamp(p) == row["stamp"], f"{p.name} changed. Scan again.")
        check(valid_name(meta.filename), "Check the suggested filenames.")
        out = dest / (meta.filename + p.suffix)
        check(
            out.name.casefold() not in names and (out == p or not os.path.lexists(out)),
            f"{out.name} already exists.",
        )
        names.add(out.name.casefold())
        entry = vr.VideoBackupEntry(
            original_path=str(p),
            original_filename=p.name,
            new_path=str(out),
            new_filename=out.name,
            original_metadata=vr.get_video_metadata(str(p)),
            new_metadata=meta,
            processed_at=now.isoformat(),
        )
        data["items"].append(
            dict(entry=entry.model_dump(), before=row["stamp"], state="pending")
        )
    dest.mkdir(exist_ok=True)
    secondary = paths[0].parent / log.name if job.get("secondary") else None
    if secondary:
        check(not os.path.lexists(secondary), "Backup name already exists.")

    def journal():
        try:
            atomic(log, data)
            if secondary:
                atomic(secondary, data)
        except OSError as error:
            raise OSError(
                f"Saving stopped. Check History before retrying. Record at {log}. {error}"
            ) from error

    journal()
    completed = []
    warnings = []
    remaining = set(paths)
    for item in data["items"]:
        if stopped():
            break
        entry = vr.VideoBackupEntry.model_validate(item["entry"])
        p, out = Path(entry.original_path), Path(entry.new_path)
        progress("Saving " + out.name)
        meta = entry.new_metadata
        try:
            if mode == "link":
                check(stamp(p) == item["before"], "Original changed.")
                out.symlink_to(p)
            else:
                publish(
                    p,
                    out,
                    item["before"],
                    lambda a, b: vr.write_metadata(
                        a, b, meta.filename, meta.description, meta.tags
                    ),
                    mode != "copy",
                )
            item.update(state="saved", after=stamp(out))
            completed.append(entry)
            remaining.remove(p)
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            item.update(state="check", error=str(e))
            warnings.append(str(e))
        journal()
    csv = dest / ("Resolve-" + batch + ".csv")
    if completed and (
        os.path.lexists(csv)
        or not vr.export_davinci_csv(
            vr.BackupLog(
                created_at=data["created_at"],
                source_directory=data["source_directory"],
                entries=completed,
            ),
            csv,
        )
    ):
        warnings.append("Could not export Resolve CSV.")
    return dict(
        count=len(completed),
        remaining=[str(p) for p in remaining],
        total=len(rows),
        log=str(log),
        folder=str(dest),
        warnings=warnings,
    )


def load(path, base=None):
    check(path.suffix.lower() == ".json", "Choose a JSON file.")
    data = json.loads(path.read_text(encoding="utf8"))
    if "version" not in data:
        old = vr.BackupLog.model_validate(data)
        data = dict(
            version=2,
            mode="legacy",
            created_at=old.created_at,
            source_directory=old.source_directory,
            items=[dict(entry=e.model_dump(), state="saved") for e in old.entries],
        )
    check(
        data["version"] == 2
        and data["mode"] in ("legacy", "copy", "link", "move", "rename"),
        "Unsupported backup version or operation.",
    )
    for item in data["items"]:
        e = vr.VideoBackupEntry.model_validate(item["entry"])
        for field in ("new", "original"):
            p = Path(getattr(e, field + "_path"))
            if not p.is_absolute():
                check(
                    base and ".." not in p.parts,
                    "Choose the base folder for these relative paths.",
                )
                p = Path(base).resolve() / p
            check(
                p.name == getattr(e, field + "_filename")
                and ".." not in p.parts
                and re.fullmatch(r"\.[a-zA-Z0-9]{1,16}", p.suffix),
                "Invalid video path in backup.",
            )
            item["entry"][field + "_path"] = str(p)
        check(
            Path(e.new_path).suffix.lower() == Path(e.original_path).suffix.lower(),
            "Mismatched file types.",
        )
    return data


def link_target(src):
    raw = os.readlink(src)
    # Windows readlink returns the extended-length path, including a UNC variant.
    if os.name == "nt":
        if raw.startswith("\\\\?\\UNC\\"):
            raw = "\\\\" + raw[8:]
        else:
            raw = raw.removeprefix("\\\\?\\")
    return Path(raw)


def problem(mode, item):
    e = item["entry"]
    src, dst = Path(e["new_path"]), Path(e["original_path"])
    if item["state"] != "saved":
        return item.get("error", "Incomplete operation. Inspect manually.")
    if mode == "copy":
        return "Original retained. No restore needed."
    if not os.path.lexists(src):
        return "Missing or already restored."
    if mode != "legacy" and stamp(src) != item.get("after"):
        return "Changed since saving."
    if mode == "link":
        if not src.is_symlink() or link_target(src) != dst:
            return "Link target changed."
    elif (
        src.is_symlink()
        or not src.is_file()
        or dst.is_symlink()
        or (src != dst and os.path.lexists(dst))
    ):
        return "Conflict. Check both paths."
    elif mode == "legacy" and not subprocess.run(
        [
            vr._ffmpeg_bin("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(src),
        ],
        capture_output=True,
    ).stdout.startswith(b"video"):
        return "This file is not a readable video."
    elif not dst.parent.is_dir():
        return "Reconnect the original folder."
    return ""


def restore(job, progress, stopped):
    data = load(Path(job["path"]), job.get("base"))
    mode = data["mode"]
    rows = []
    for item in data["items"]:
        e = item["entry"]
        rows.append(
            dict(
                source=e["new_path"],
                target=e["original_path"],
                metadata=e["original_metadata"],
                issue=problem(mode, item),
                identity=(
                    stamp(Path(e["new_path"]))
                    if os.path.lexists(e["new_path"])
                    else None
                ),
            )
        )
    preview = dict(mode=mode, rows=rows)
    if job["action"] == "preview":
        return preview
    check(job.get("preview") == preview, "Backup or files changed. Preview again.")
    count = 0
    for item, row in zip(data["items"], rows):
        if stopped():
            break
        if row["issue"] or problem(mode, item):
            continue
        src, dst = Path(row["source"]), Path(row["target"])
        progress("Restoring " + src.name)
        check(stamp(src) == row["identity"], "File changed. Preview again.")
        if mode == "link":
            src.unlink()
        else:
            meta = vr.OriginalMetadata.model_validate(row["metadata"])
            publish(
                src, dst, stamp(src), lambda a, b: vr.restore_metadata(a, b, meta), True
            )
        count += 1
    return count
