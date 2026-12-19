# In-app model downloads and selection

**Implementation handoff · Smart Video Rename desktop · branch `local-video-inference`**

A new user should be able to install the desktop app, choose a model, see exactly how much will download, and get a filename suggestion without Terminal, Python, Ollama, a Google account or an API key. After installation the same workflow must work offline. This document proposes the next implementation. The current build still requires an external runtime.

## First milestone

Prove one complete path on a clean Apple Silicon Mac. Bundle a pinned llama.cpp runtime, download SmolVLM2 and its matching vision projector inside the app, verify both, launch the bundled runtime and analyse the sample surfer image. Quit, disconnect the network, reopen and repeat. Then add Qwen and verify that switching actually changes the loaded model. Keep the native interfaces portable for Windows and Linux. Enable managed downloads on each target only after testing its packaged runtime.

**Why start here?** The current SmolVLM path already uses llama.cpp. Qwen uses Ollama. One bundled runtime removes two installation guides and lets the app control the exact weights. Qwen on llama.cpp is a proposed migration. Keep the working Ollama path available until the comparison below passes.

## What the user should see

Keep **Connect → On this device** as the default for a new profile. Show two selectable rows with a radio indicator, plain-language purpose, total download size, installation status and one primary action. Show the active model above the clip list and before analysis. Use the same picker in Settings → Local models and Advanced options.

| Choice | Suggested copy | Initial action |
| --- | --- | --- |
| Qwen3-VL 4B Instruct | Recommended for detail and movement. Takes longer per clip. | Download & use · 3.33 GB |
| SmolVLM2 2.2B Instruct | Smaller and faster for simple shots. May miss movement or cuts. | Download & use · 1.71 GB |

These are decimal download sizes for the file pairs below. Show free disk space and extra space needed before starting. Measure peak memory on supported machines before publishing RAM requirements. If Qwen cannot fit, explain why and offer SmolVLM. Never silently switch models. Avoid a speed promise based on synthetic samples.

1. **Select.** Clicking a row previews details without downloading or replacing the active model. Show publisher, source, licence, size, compatibility and whether the model is installed. Keep sample mode available without a download.
2. **Download & use.** Confirm the total bytes, destination and optional speech download. Show combined progress across files, individual stage, transferred bytes, speed and an ETA when stable. Let the user navigate away, pause, resume or cancel. Reopening the app should recover a partial download and offer Resume.
3. **Verify and load.** Show Verifying, then Starting model. Use a bundled image to check vision and structured output. Only show Ready after a valid result. A successful download alone does not establish that the model can run.
4. **Use.** An installed row has **Use model**. The active row says **In use**. A new selection becomes active only after it loads successfully. Persist the last successful provider, model ID and revision. Restore them on relaunch, recheck local files and lazy-load before analysis. A saved Google key must never override an explicit local choice.
5. **Manage.** Show installed size, location, version, update availability, Repair and Remove. Keep the previous version until an update passes verification. Confirm removal with the reclaimable size. Removing the active model returns to selection. Never delete external caches, clips, backups or another model's shared files.

Allow folder scanning while setup runs. Disable **Suggest names** until the chosen model is ready, with an inline explanation and a route to finish setup. Pin the model for a running batch. Keep reviewed suggestions when switching. Offer **Reanalyse selected** with confirmation before replacing edits. Show which model produced each result, especially for mixed batches.

Keep Google, Luna and Haiku under an explicit cloud choice with existing consent and billing prompts. Put user-managed Ollama and llama.cpp under **Advanced → External runtime**. List installed vision-capable models, verify server identity and capabilities, and label the exact variant. Distinguish Qwen 4B Instruct from plain 4B. Never route managed requests to a server discovered on a familiar port.

## Where to change the code

| Existing location | Work |
| --- | --- |
| `desktop/app/page.tsx` | Replace `localModels`, `localPicker` and unconditional local Continue with a shared picker backed by native state. Fix startup restoration of the saved Google account. Keep secrets out of preferences. |
| `desktop/app/model.ts` | Add typed model snapshots, installation progress, selection and result provenance. Keep provider, model family, runtime and revision separate. |
| `desktop/src-tauri/src/main.rs` | Add a Rust model manager with separate download and runtime state. The current `execute` command serializes one-shot worker jobs behind `JOB`. Downloads must not hold that lock or reuse the batch stop file. |
| `desktop/src-tauri/tauri.conf.json`, `desktop/src-tauri/Cargo.toml`, `desktop/package_engine.py` | Package a versioned native runtime and its required libraries per architecture. Retain the Python worker and FFmpeg. Keep networking native and preserve the WebView CSP. Include licences and verify signing in the installed bundle. |
| `desktop_worker.py`, `video_rename.py`, `vision.py` | Resolve managed jobs from the native selection. Pass a private runtime descriptor through worker stdin. Route managed Qwen and SmolVLM through the llama.cpp adapter. Preserve frame sampling, duplicate filtering, metadata validation and the review-before-save path. Keep CLI and external runtime compatibility. |
| `scripts/compare_local.py`, `tests/test_desktop.py` | Extend the benchmark to target the managed runtime explicitly. Assert the running revision and backend so an installed Ollama model cannot mask a packaging failure. |

### Native contract

Bundle one reviewed catalog with the app. Expose display data to the UI. Accept known IDs only from the WebView. Resolve URLs, filenames, runtime arguments and file locations in native code.

- `list_local_models()` returns catalog and disk state, free bytes, compatibility reasons, active ID and revision, and in-flight operations.
- `install_model(id, activate_after_install)` returns an operation ID. Repeated clicks join the same operation. Support `pause_install`, `resume_install` and `cancel_install` by operation ID. Pause retains partials. Cancel explains and removes only that operation's partial files.
- `activate_model(id)`, `repair_model(id)` and `remove_model(id)` validate busy state and return actionable errors. Reject arbitrary paths or URLs.
- Emit `model-progress` events with operation ID, model ID, revision, stage, downloaded bytes, total bytes and optional error code. Rehydrate from a snapshot after navigation or restart. Ignore stale events from cancelled or superseded operations.
- Store installation and activation separately. An installed model can be unloaded. Only the runtime that passed the probe for the selected revision may handle a batch. If switching fails, restore the previous selection and reload it if necessary. Surface failure without sending any footage elsewhere.

### Pinned catalog candidates

The following file sizes and SHA-256 values came from the [Qwen repository metadata](https://huggingface.co/api/models/Qwen/Qwen3-VL-4B-Instruct-GGUF?blobs=true) and [SmolVLM repository metadata](https://huggingface.co/api/models/ggml-org/SmolVLM2-2.2B-Instruct-GGUF?blobs=true). Recheck these against downloaded bytes, the chosen runtime and redistribution terms before release. The projector is required for image input.

**Qwen** · [Qwen/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266) · revision `1cd86afb9a95c410a6038ab3b40d8b578c892266`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Qwen3VL-4B-Instruct-Q4_K_M.gguf | 2497281664 | `66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a` |
| mmproj-Qwen3VL-4B-Instruct-F16.gguf | 836180256 | `256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331` |

**SmolVLM** · [ggml-org/SmolVLM2-2.2B-Instruct-GGUF](https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/tree/1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91) · revision `1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| SmolVLM2-2.2B-Instruct-Q4_K_M.gguf | 1112602656 | `0cf76814555b8665149075b74ab6b5c1d428ea1d3d01c1918c12012e8d7c9f58` |
| mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf | 592523200 | `ae07ea1facd07dd3230c4483b63e8cda96c6944ad2481f33d531f79e892dd024` |

Build URLs as `https://huggingface.co/{repo}/resolve/{revision}/{filename}`. Pin the runtime version, chat template, context size and projector pairing in the catalog. Start testing with the existing 12,288-token Qwen and 8,192-token SmolVLM contexts. Check peak memory and context overflow with six frames plus transcript.

### Download and runtime behavior

- Use the app-local data directory under `models/<id>/<revision>/`. Keep staging and final files on the same volume. Preflight remaining bytes, retained update copies and a documented safety margin. Recheck as data arrives and fail cleanly on disk exhaustion.
- Stream HTTPS downloads to partial files. Follow only trusted download redirects. Persist the revision, expected size, progress and validator. Resume only for a matching range response and validator. Restart that file safely if the server ignores the range or returns changed content. Retry transient errors with backoff. Never log signed URLs.
- Check length and SHA-256 for every file. Commit the verified pair atomically with an installation record. Recover safely from interruption between files. A failed hash should offer a fresh download of the affected component. Keep the old working version intact.
- Launch the bundled [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) with explicit local model and projector paths and remote fetching disabled. Use loopback only, a per-launch secret and an app-owned child handle. Verify readiness, model identity and vision output before sending user frames. Handle port collisions, startup timeout, out-of-memory and unexpected exit. Shut down only the app's child on exit or switch.
- **Speech is a separate dependency.** Today `transcribe_audio()` calls `whisper.load_model("turbo")`, which may initiate a hidden download. Offer **Visual only** by default and **Include speech** with a separately sized, verified Whisper download. Skip extraction and transcription entirely when disabled. When offline with missing weights, offer visual-only analysis or return to setup. Do not claim full offline readiness until this works.
- Show user-facing recovery actions for missing files, insufficient storage, failed verification, incompatible hardware and invalid output. Keep paths, footage, prompts and credentials out of diagnostics. No automatic cloud fallback.

## Release checks

1. **Clean machine.** Install the packaged build on a fresh profile with no runtimes, model cache, Python, keys or shell setup. Download one model, analyse a real clip, review a suggestion and save a copy. Confirm the original remains unchanged.
2. **Download resilience.** Test a dropped connection, quit/relaunch, pause/resume, cancel, duplicate click, ignored Range, changed validator, truncated body, bad hash, disk full and failed update. Use tiny fixtures and a mock server in CI. No multi-gigabyte CI downloads.
3. **Selection.** Install both models. Switch A → B → A, inspect the actual loaded revision, relaunch and repeat with a saved Google account. Test a switch during analysis, a failed load, deleting the active model and an occupied port. Preserve pending edits.
4. **Privacy.** Block outbound networking after setup. Analyse silent and spoken clips with speech disabled, then enabled with cached weights. Confirm no remote requests, surprise downloads or cloud fallback. Check external servers and caches survive app shutdown and uninstall operations.
5. **Quality.** Run `desktop/.venv/bin/python scripts/compare_local.py --samples` as the existing external-runtime baseline. Repeat against the managed binaries with identical individual frames. Capture cold and warm latency, peak memory, valid metadata, motion direction and coverage of cuts. Add representative camera originals, dialogue and clapperboards with permission. The existing synthetic run showed Qwen could identify left-to-right motion, SmolVLM missed direction and neither reliably summarized the three-shot montage.
6. **Regression.** Run `desktop/.venv/bin/python -m pytest -q`, the new Rust tests, and `npm run build` inside desktop. Exercise the signed packaged app separately. Verify Gemini, Luna, Haiku, external runtimes, review, backup and restore still work.

**Done means** a first-time user can pick, download, switch, repair and remove local models from the app, see what will run before processing, and use installed models offline without a terminal. Subscription authentication and additional model families are separate work.
