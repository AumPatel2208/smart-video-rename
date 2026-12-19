# Smart Video Rename desktop

The Tauri app uses a local Next.js static export and a bundled Python worker. The original Python CLI and NiceGUI launchers remain available. The existing release workflow still builds the older app. This desktop build is for local testing until installer signing, clean-machine testing and dependency licence review are complete.

## First use

Choose **Try sample clips** to explore the flow offline. The sample uses stills and prewritten suggestions. It never touches your footage.

On Apple Silicon choose **Connect → On this device → Download & use**. SmolVLM2 needs 1,705,125,856 bytes plus 256 MB of free space. Setup verifies both files and tests the bundled server on a surfer image. You can scan clips while it runs. Resume interrupted downloads from Connect. After setup the model starts locally on demand and uses frames only. Removing it leaves external caches untouched.

For a server you manage yourself choose **Advanced → External runtime**.

- **Qwen3-VL** — start Ollama and run `ollama pull qwen3-vl:4b-instruct`. The app uses port 11434. Other Ollama options require pulling the exact model shown.
- **SmolVLM2** — run `llama-server -hf ggml-org/SmolVLM2-2.2B-Instruct-GGUF:Q4_K_M --port 18081 -c 8192` with llama.cpp. Keep it running. The app uses whichever model that server loads.

To compare both on your own footage, run both servers and use `desktop/.venv/bin/python scripts/compare_local.py clip1.mp4 clip2.mov` from the repository root. This reads frames only, skips transcription and prints per-clip inference times and metadata. It never renames files. Qwen3-VL 4B Instruct and SmolVLM receive separate images for better motion cues. Other Ollama models receive a faster contact sheet for multiple frames. Use `--shared-sheet` or `--separate` to force identical image layouts. Timings include any model loading triggered by requests.

Run `desktop/.venv/bin/python scripts/compare_local.py --samples` to recreate five temporary clips from the included artwork and a moving square. In one Apple Silicon test, Qwen3-VL 4B Instruct correctly described left-to-right motion. SmolVLM2 was faster on still subjects and omitted direction. Both missed the full cliffs → surfer → lighthouse sequence. Qwen described only the first shot and SmolVLM returned invalid metadata. Review multi-shot suggestions carefully. The samples do not test real camera footage, sound or slate reading.

**OpenAI** and **Anthropic** use session-only API keys. Luna and Haiku receive sampled images only. These calls use API billing, separate from consumer subscriptions.

For **Google Gemini**, use **Connect** to open [Google AI Studio](https://aistudio.google.com/apikey), select a project, create a key and paste it into the app. Test connection lists the models available to that project. Remember is optional and uses your OS keychain. Settings can copy an existing key from the old app. Its original settings file stays unchanged.

Scanning, reviewing, saving and restoring are local. Gemini analysis sends smaller videos, including available audio, to Google. Desktop Gemma analysis uses frames only. Eligible API projects have limited free usage. Paid projects charge for input and output tokens even if you discard the names. The estimate for Gemini 2.5 Flash-Lite uses illustrative rates and token counts. For other models check [Google pricing](https://ai.google.dev/gemini-api/docs/pricing) and [your project billing](https://aistudio.google.com/billing). Check [data terms](https://ai.google.dev/gemini-api/terms) before sending private footage.

Choose a folder, select clips and review the destination. Advanced options include extensions, model code, proxy size, concurrency, clapperboard detection and moving originals. Select **Suggest names** and check the analysis prompt. Edit names and metadata or leave review without saving. Stop finishes work already in flight.

- **Save copies** starts each desktop batch. Renamed copies go in Renamed by default. The original CLI retains its existing behavior and can remove originals.
- **Rename in place** and **Move and rename** require confirmation. Both can break editing project links. Back up footage separately first.
- **Create symbolic links** leaves the original files in place. Links depend on the originals staying at those paths. Windows may require link privileges or Developer Mode. On unsupported drives choose a different destination or save copies. Metadata for links is recorded in JSON and DaVinci Resolve CSV.

## Recovery

Use History to preview a restore, reveal a record or export one or more JSON files. Export to another drive before clearing app data. Optionally enable a second JSON copy beside your originals. The primary records are in the Backups folder in local app data for com.smartvideorename.desktop.

Open backup JSON accepts desktop records and old CLI backups. Select the original working directory for relative CLI paths. Restore only records you trust. Preview lists conflicts. Copy batches never replace originals. Link recovery removes unchanged links only. Rename and move recovery remux the logged metadata and restore filenames. This cannot reconstruct missing media or guarantee a byte-identical original. Inspect interrupted items before retrying. Use the desktop app for version 2 records.

## Development

Install Node.js 22 or newer, stable Rust, Python 3.11 or 3.12, FFmpeg and the [Tauri build prerequisites](https://v2.tauri.app/start/prerequisites/) for the target OS. From the repository root on macOS or Linux run

```sh
python3 -m venv desktop/.venv
desktop/.venv/bin/python -m pip install -r desktop/requirements.txt
desktop/.venv/bin/python -m pytest
cd desktop
npm ci
npm run tauri dev
```

On Windows use Python from desktop/.venv/Scripts/python.exe. Development runs the Python script directly. A browser-only preview supports sample clips but cannot run native operations.

For a package, put trusted platform binaries for ffmpeg and ffprobe in the repository bin directory, with .exe suffixes on Windows. From desktop run

```sh
.venv/bin/python package_engine.py
npm run tauri build
```

Use `npm run tauri build -- --bundles app` for a local macOS app only. Rebuild the worker after Python changes. Bundles are under src-tauri/target/release/bundle. Build separately on each target. Windows and Linux installers still need native verification. Before distributing, verify FFmpeg redistribution terms and test on a clean system with no Python or FFmpeg on PATH.

### Apple Silicon build and smoke test

The packager expects the arm64 Homebrew llama.cpp 6780 bottle (b22572e9) at `/opt/homebrew/Cellar/llama.cpp/6780` on the build machine. It stages the server, libraries, licence and sample inside the engine resource. After building the app, run from `desktop/src-tauri` with a dedicated scratch directory. The first run downloads the pinned pair. Repeat with the internet disconnected and the same directory to check reuse.

```sh
SURF_ROOT="$TMPDIR/svr-smoke" SURF_ENGINE="$PWD/target/release/bundle/macos/Smart Video Rename.app/Contents/Resources/engine" cargo test --release packaged_surf -- --ignored --nocapture
```

This test launches the packaged engine, probes vision, generates a sample clip, analyses it and saves a copy. It checks the original bytes. It does not exercise the WebView or installer.
