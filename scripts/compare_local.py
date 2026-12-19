"""Compare local models on the same frames without modifying source clips."""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_rename as vr
import vision


def samples(directory):
    """Generate three still clips, a left-to-right motion test and two hard cuts."""

    def render(*args):
        subprocess.run(
            [vr._ffmpeg_bin("ffmpeg"), "-loglevel", "error", *args], check=True
        )

    source = Path(__file__).resolve().parents[1] / "desktop/public/sample.png"
    clips = []
    for i, subject in enumerate(("cliffs", "surf", "lighthouse")):
        clip = directory / f"{subject}.mp4"
        render(
            "-loop",
            "1",
            "-i",
            source,
            "-vf",
            f"crop=512:1024:{512*i}:0,scale=320:640",
            "-t",
            "3",
            "-r",
            "8",
            "-pix_fmt",
            "yuv420p",
            clip,
        )
        clips.append(clip)
    motion = directory / "motion.mp4"
    render(
        "-f",
        "lavfi",
        "-i",
        "color=white:s=640x360:d=6",
        "-f",
        "lavfi",
        "-i",
        "color=red:s=90x90:d=6",
        "-filter_complex",
        "overlay=x=20+80*t:y=135",
        "-pix_fmt",
        "yuv420p",
        motion,
    )
    sequence = directory / "sequence.mp4"
    render(
        "-i",
        clips[0],
        "-i",
        clips[1],
        "-i",
        clips[2],
        "-filter_complex",
        "concat=n=3:v=1:a=0",
        sequence,
    )
    return [*clips, motion, sequence]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=Path)
    parser.add_argument(
        "--samples", action="store_true", help="Generate five temporary test clips"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(vision.LOCAL),
        default=["qwen3-vl:4b-instruct", vision.SMOL],
    )
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--separate",
        action="store_false",
        dest="shared_sheet",
        default=None,
        help="Give all models individual frames",
    )
    layout.add_argument(
        "--shared-sheet",
        default=None,
        action="store_true",
        help="Give all models the identical Ollama contact sheet",
    )
    args = parser.parse_args()
    if not args.samples and not args.clips:
        parser.error("Provide clips or use --samples.")
    with tempfile.TemporaryDirectory() as directory:
        if args.samples:
            args.clips.extend(samples(Path(directory)))
        return compare(args)


def compare(args):
    failed = False
    for clip in args.clips:
        with tempfile.TemporaryDirectory() as tmp:
            frames = vr.extract_frames(str(clip), tmp, 7)
            if not frames:
                raise ValueError(f"No frames from {clip}")
            for model in args.models:
                start = time.monotonic()
                try:
                    result = vr.VideoMetadata(
                        **vision.infer(
                            model, frames, "", False, shared_sheet=args.shared_sheet
                        )
                    ).model_dump_json()
                except ValueError as exc:
                    result = str(exc)
                    failed = True
                print(
                    clip.name,
                    model,
                    f"{time.monotonic()-start:.1f}s",
                    result,
                    flush=True,
                )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
