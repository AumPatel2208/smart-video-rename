# Smart Video Rename desktop

The Tauri app uses a local Next.js static export and a bundled Python worker. The original Python CLI and NiceGUI launchers remain available. The existing release workflow still builds the older app. This desktop build is for local testing until installer signing, clean-machine testing and dependency licence review are complete.

## First use

Choose **Try sample clips** to explore the flow offline. The sample uses stills and prewritten suggestions. It never touches your footage.

For real suggestions, use **Connect** to open [Google AI Studio](https://aistudio.google.com/apikey), select a project, create a key and paste it into the app. Test connection lists the models available to that project. Remember is optional and uses your OS keychain. Settings can copy an existing key from the old app. Its original settings file stays unchanged.

Scanning, reviewing, saving and restoring are local. Analysis sends smaller videos, including available audio, to Google. Gemma uses frames and a local Whisper transcript instead. Whisper may download its model on first use. Eligible API projects have limited free usage. Paid projects charge for input and output tokens even if you discard the names. The estimate for Gemini 2.5 Flash-Lite uses illustrative rates and token counts. For other models check [Google pricing](https://ai.google.dev/gemini-api/docs/pricing) and [your project billing](https://aistudio.google.com/billing). Check [data terms](https://ai.google.dev/gemini-api/terms) before sending private footage.

Choose a folder, select clips and review the destination. Advanced options include extensions, model code, proxy size, concurrency, clapperboard detection and moving originals. Select **Suggest names** and check the upload prompt. Edit names and metadata or leave review without saving. Stop finishes work already in flight.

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
