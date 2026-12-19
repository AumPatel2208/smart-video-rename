import json
import shutil
import subprocess
from pathlib import Path
import pytest
import desktop_engine as engine
import desktop_worker as worker
import video_rename as vr


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "Côte & sea"
    source.mkdir()
    video = source / "A.MOV"
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required for media round trips")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=128x72:d=1",
            "-metadata",
            "title=Before",
            "-c:v",
            "mpeg4",
            str(video),
        ],
        check=True,
    )
    scan = run({"action": "scan", "folder": str(source), "extensions": "mov"}, tmp_path)
    row = scan["clips"][0]
    assert row["image"].startswith("data:image/jpeg")
    row["meta"] = dict(filename="Sunset", tags=["sea"], description="A sunset")
    return dict(
        action="save",
        rows=[row],
        folder=str(source),
        dest="",
        mode="copy",
        secondary=True,
    )


def run(job, root, stop=lambda: False):
    return worker.run(job, root, stop)


@pytest.mark.parametrize("mode", ["copy", "rename", "link", "move"])
def test_round_trip(tmp_path, job, mode):
    p = Path(job["rows"][0]["path"])
    before = p.read_bytes()
    result = run(dict(job, mode=mode, confirmed=True), tmp_path)
    assert result["count"] == 1
    out = Path(result["folder"]) / "Sunset.MOV"
    assert next(out.parent.glob("*.csv")).read_text().count("Sunset.MOV") == 1
    if mode in ("copy", "link"):
        assert before == p.read_bytes()
    else:
        assert not p.exists()
    if mode == "link":
        assert out.is_symlink()
    else:
        assert vr.get_video_metadata(str(out)).title == "Sunset"
    saved = run(dict(action="history"), tmp_path)[0]
    assert saved["count"] == 1
    assert (
        run(dict(action="export", paths=[saved["path"]], dest=str(tmp_path)), tmp_path)
        == 1
    )
    exported = tmp_path / Path(saved["path"]).name
    assert (
        exported.read_bytes()
        == Path(result["log"]).read_bytes()
        == (p.parent / exported.name).read_bytes()
    )
    req = dict(action="preview", path=str(exported))
    view = run(req, tmp_path)
    assert out.exists()
    assert run(dict(req, action="restore", preview=view), tmp_path) == int(
        mode != "copy"
    )
    assert p.exists() and vr.get_video_metadata(str(p)).title == "Before"
    assert out.exists() == (mode == "copy")
    if mode in ("copy", "link"):
        assert before == p.read_bytes()


@pytest.mark.parametrize("name", ["../escape", "NUL", "x/y", "a:b", ""])
def test_invalid_names(job, tmp_path, name):
    job["rows"][0]["meta"]["filename"] = name
    with pytest.raises(ValueError):
        run(job, tmp_path)


def test_guard_originals(job, tmp_path):
    with pytest.raises(ValueError, match="Confirm"):
        run(dict(job, mode="rename"), tmp_path)
    original = Path(job["rows"][0]["path"])
    original.touch()
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        run(job, tmp_path)
    assert original.read_bytes() == b"changed"


def test_changed_link(job, tmp_path):
    result = run(dict(job, mode="link"), tmp_path)
    link = Path(result["folder"]) / "Sunset.MOV"
    req = dict(action="preview", path=result["log"])
    view = run(req, tmp_path)
    link.unlink()
    link.write_text("keep me")
    with pytest.raises(ValueError, match="Preview again"):
        run(dict(req, action="restore", preview=view), tmp_path)
    assert link.read_text() == "keep me"


def test_broken_link(job, tmp_path):
    result = run(dict(job, mode="link"), tmp_path)
    p = Path(job["rows"][0]["path"])
    p.rename(p.with_name("moved.MOV"))
    req = dict(action="preview", path=result["log"])
    assert run(dict(req, action="restore", preview=run(req, tmp_path)), tmp_path) == 1
    assert not (Path(result["folder"]) / "Sunset.MOV").is_symlink()


def test_no_clobber(job, tmp_path):
    dest = Path(job["folder"]) / "Renamed"
    dest.mkdir()
    (dest / "Sunset.MOV").write_bytes(b"keep")
    with pytest.raises(ValueError, match="exists"):
        run(job, tmp_path)
    assert (dest / "Sunset.MOV").read_bytes() == b"keep"


def test_interrupted(job, tmp_path):
    result = run(job, tmp_path, lambda: True)
    assert result["count"] == 0
    assert run(dict(action="preview", path=result["log"]), tmp_path)["rows"][0]["issue"]


def test_no_journal_no_rename(job, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("full")

    monkeypatch.setattr(engine, "atomic", fail)
    with pytest.raises(OSError):
        run(dict(job, mode="rename", confirmed=True), tmp_path)
    assert Path(job["rows"][0]["path"]).exists()


def test_legacy(sample_backup, tmp_path):
    record = tmp_path / "old.json"
    sample_backup.entries[0].original_path = "old.mp4"
    vr.save_backup(sample_backup, record)
    with pytest.raises(ValueError, match="base folder"):
        engine.load(record)
    assert engine.load(record, tmp_path)["mode"] == "legacy"
    record.write_text(json.dumps({"version": 9}))
    with pytest.raises(ValueError, match="Unsupported"):
        engine.load(record)


def test_single_analysis(job, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "credentials", lambda job, root: "fake")
    calls = []

    def suggest(*args, **kwargs):
        calls.append(1)
        vr._on_usage(type("Usage", (), dict(total_token_count=900)))
        return vr.VideoMetadata.model_validate(job["rows"][0]["meta"])

    monkeypatch.setattr(vr, "analyze_video", suggest)
    result = run(
        dict(
            job,
            action="analyse",
            proxy=20,
            slate=False,
            workers=1,
            key="fake",
            model="gemini-2.5-flash",
        ),
        tmp_path,
    )
    assert result[0]["tokens"] == 900
    assert run(job, tmp_path)["count"] == 1
    assert calls == [1]


def test_key_migration_does_not_replace_active_key(tmp_path, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    vault = MagicMock()
    monkeypatch.setitem(sys.modules, "keyring", vault)
    monkeypatch.setattr(worker, "legacy_keys", lambda: ["example-key-1234"])
    monkeypatch.setattr(
        vr, "model_options_from_models", lambda _: {"gemini-demo": "Demo"}
    )
    result = run(dict(action="connect", legacy=0, remember=True, uid="old"), tmp_path)
    assert result["uid"] != "old"
    vault.set_password.assert_called_once_with(
        worker.SERVICE, result["uid"], "example-key-1234"
    )
    assert "example-key" not in (tmp_path / "accounts.json").read_text()


def test_duplicate_output_rejected_before_changes(job, tmp_path):
    row = job["rows"][0]
    other = Path(job["folder"]) / "B.MOV"
    shutil.copyfile(row["path"], other)
    job["rows"].append(dict(row, path=str(other), stamp=engine.stamp(other)))
    with pytest.raises(ValueError, match="already exists"):
        run(dict(job, mode="rename", confirmed=True), tmp_path)
    assert Path(row["path"]).exists() and other.exists()


def test_restore_legacy_media(job, tmp_path):
    saved = run(dict(job, mode="rename", confirmed=True), tmp_path)
    current = json.loads(Path(saved["log"]).read_text())
    legacy = tmp_path / "cli.json"
    legacy.write_text(
        json.dumps(
            dict(
                created_at=current["created_at"],
                source_directory=job["folder"],
                entries=[current["items"][0]["entry"]],
            )
        )
    )
    req = dict(action="preview", path=str(legacy))
    view = run(req, tmp_path)
    assert view["mode"] == "legacy" and not view["rows"][0]["issue"]
    assert run(dict(req, action="restore", preview=view), tmp_path) == 1
    assert vr.get_video_metadata(job["rows"][0]["path"]).title == "Before"


@pytest.mark.parametrize(
    "model,host",
    [
        ("qwen3-vl:4b", "127.0.0.1"),
        ("smolvlm2-2.2b", "127.0.0.1"),
        ("gpt-6-luna", "api.openai.com"),
        ("claude-haiku-5-5", "api.anthropic.com"),
    ],
)
def test_frame_analysis(job, tmp_path, monkeypatch, model, host):
    import vision

    monkeypatch.setattr(vr, "extract_audio", lambda *_: pytest.fail("audio extraction"))
    monkeypatch.setattr(vr, "transcribe_audio", lambda *_: pytest.fail("Whisper download"))
    monkeypatch.setattr(
        worker, "credentials", lambda *_: pytest.fail("Google credentials")
    )
    monkeypatch.setattr(vr.genai, "Client", lambda **_: pytest.fail("Google client"))
    calls = []

    def respond(connection, path, payload, headers=None):
        calls.append(connection.host)
        assert "google-secret" not in str((payload, headers))
        if host == "127.0.0.1":
            assert not headers
        else:
            assert "provider-secret" in str(headers)
        text = json.dumps(
            dict(
                filename="../Blue Sky!",
                description="Blue sky",
                tags=["blue", "sky", "day"],
                scene="1",
                shot="A",
                take=None,
            )
        )
        if path == "/api/chat":
            return {"message": {"content": text}}
        if path == "/v1/chat/completions":
            return {"choices": [{"message": {"content": text}}]}
        if path == "/v1/responses":
            return {"output": [{"content": [{"type": "output_text", "text": text}]}]}
        assert path == "/v1/messages"
        return {"content": [{"type": "text", "text": text}]}

    monkeypatch.setattr(vision, "request", respond)
    result = run(
        dict(
            job,
            action="analyse",
            model=model,
            key="google-secret",
            providerKey="provider-secret",
            workers=3,
            proxy=20,
            slate=True,
        ),
        tmp_path,
    )
    assert calls == [host]
    assert result[0]["meta"]["filename"] == "blue_sky"
    assert result[0]["meta"]["shot"] == "A"


def test_local_failure_stays_local(job, tmp_path, monkeypatch):
    import vision

    monkeypatch.setattr(worker, "credentials", lambda *_: pytest.fail("cloud fallback"))
    monkeypatch.setattr(
        vision, "request", lambda *_: {"message": {"content": "invalid"}}
    )
    result = run(
        dict(
            job, action="analyse", model="qwen3-vl:4b", workers=1, proxy=20, slate=False
        ),
        tmp_path,
    )
    assert result[0]["error"] and not result[0]["meta"]


def test_unknown_model_never_uses_google(tmp_path, monkeypatch):
    monkeypatch.setattr(vr.genai, "Client", lambda **_: pytest.fail("Google fallback"))
    with pytest.raises(ValueError, match="Unknown model"):
        vr.run_processing(str(tmp_path), model="qwen3-vl:typo", dry_run=True)


def test_shared_sheet_matches_ollama(tmp_path, monkeypatch):
    from PIL import Image
    import vision

    frames = []
    for color in ("blue", "red"):
        path = tmp_path / (color + ".jpg")
        Image.new("RGB", (32, 32), color).save(path)
        frames.append(path)
    seen = []

    def generate(model, images, *args):
        seen.append(images)
        return json.dumps(
            dict(
                filename="blue_red",
                description="Two colours",
                tags=["blue", "red", "colour"],
            )
        )

    monkeypatch.setattr(vision, "generate", generate)
    vision.infer("qwen3-vl:4b", frames, "", False)
    vision.infer(vision.SMOL, frames, "", False, shared_sheet=True)
    vision.infer(vision.SMOL, frames, "", False)
    vision.infer("qwen3-vl:4b-instruct", frames, "", False)
    assert seen[2] == seen[3]
    assert seen[0] == seen[1]
    assert len(seen[0]) == 1 and len(seen[2]) == 2


def test_comparison_retains_motion_and_scene_changes(tmp_path):
    from scripts.compare_local import samples
    import vision

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required for sample clips")
    for clip, count in zip(samples(tmp_path), [1, 1, 1, 6, 3]):
        folder = tmp_path / clip.stem
        folder.mkdir()
        frames = vr.extract_frames(str(clip), str(folder), 7)
        assert len(vision.unique_frames(frames)) == count
