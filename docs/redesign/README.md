# Smart Video Rename · Desktop design review

**Proposal only.** A first-time user should be able to name three clips, understand what Google receives and what it might cost, and find the originals again without opening a terminal.

[1 · Connect](connect.png) / [2 · Choose clips](choose.png) / [3 · Rename warning](review.png)

## Liquid Glass across platforms

Use Choose clips as the visual reference for all three screens. Keep its floating filmstrip sidebar, selected glass capsule and blue primary action. Use a single sidebar for progress. Use system fonts and native window buttons. Layer a pale blue and lavender background beneath translucent surfaces with soft highlights and fine light rims. Keep footage untinted. Reserve amber for warnings and red for the final destructive action.

Build shared Tauri webview controls with backdrop blur and saturation where supported. If blur is unavailable or slow, keep the shape and hierarchy with solid pale surfaces and a crisp blue action. Respect reduced transparency, reduced motion and high contrast, with an explicit Simplify effects setting. Verify focus rings and text contrast in both treatments.

## Saving a batch

Start every new batch on **Save copies**. Show the mode, selected count and destination throughout review. Changing modes reuses suggestions. Derive checkboxes, summary and confirmation from the same selection (the warning mockup illustrates the dialog only). Disable saving with no selection.

- **Save copies** creates independent renamed videos with embedded metadata in a separate destination. Show estimated disk space. Keep source names and bytes unchanged.
- **Rename in place** hides the destination picker. On selection show “This changes your original files and may break links in editing projects.” At save, name the folder and count. Explain that names and metadata change, no copies are made and the recovery log cannot replace lost footage. Default focus to Cancel. Require explicit Rename originals each batch.
- **Create symbolic links · Advanced** creates named pointers in another folder. Explain “Moving or deleting the originals can break these links. Editing through a link can change the original.” Save suggested metadata in JSON and Resolve CSV only. Never remux through a link. Label the action Create N links.

Use [Python file symlinks](https://docs.python.org/3/library/os.html#os.symlink) on macOS, Linux and Windows. Before paid analysis and again before saving, test a unique temporary file link in the chosen destination, verify resolution and clean up only the probe. Windows may require Developer Mode or link privileges. Explain permission and unsupported drive errors with Choose another folder, Retry and Save copies. Never auto-elevate or silently switch modes.

Use absolute file targets, reject source links and occupied output paths including dangling links. Record each created link and its target. Undo removes only verified unchanged links, including broken ones, without following them. Skip replacements and report conflicts. Test on all three systems with denied permissions, unsupported volumes, disconnected originals, collisions, partial batches and undo. Verify source hashes and unchanged source paths for links and copies.

 Use native window controls on each OS. Keep the main action visible at small window heights. Collapse the sidebar into a step indicator and stack each original above its editable name at narrow widths. Use visible keyboard focus, text alongside status icons and accessible names for every clip checkbox.

## First visit

Offer “Try sample clips” using bundled examples and prewritten results, with no key or network. History and restore also work without a key. For real suggestions, explain that an API key lets this app use a Google project’s allowance. Returning users with a working key go straight to Choose clips.

1. Open [Google AI Studio](https://aistudio.google.com/apikey) in the browser and sign in. Accept Google’s terms if prompted.
2. Choose Create API key. Select or create a project. Check its [billing status](https://aistudio.google.com/billing) before continuing. Link to [Google’s key guide](https://ai.google.dev/gemini-api/docs/api-key) for existing projects and access issues.
3. Copy the key, paste it into the masked field and select Test connection. Check model access without sending footage. Offer session-only use or save in the OS credential store. Allow adding, switching and removing keys in Settings. Never print secrets in logs. Offer explicit migration of existing saved credentials.
4. On failure distinguish invalid key, unavailable model, offline and exhausted quota. Provide the relevant fix and Retry. Never automatically enable billing or switch to another key.

### What does it cost?

Local browsing, editing suggestions, saving, exporting and restoring use no Gemini tokens. **Suggest names sends a smaller video to Google and can cost money even if you never save.** Show whether the proxy contains audio. Explain [Google’s data terms](https://ai.google.dev/gemini-api/terms) before upload, including potential product improvement use on unpaid services where applicable. Let users back out.

Eligible projects can use supported models free within [limits](https://ai.google.dev/gemini-api/docs/rate-limits). A consumer Gemini subscription is unnecessary. Check [API billing](https://ai.google.dev/gemini-api/docs/billing) separately. A paid project can incur charges from its first request. Tokens are units Google counts for the prompt, video, audio and generated answer, including applicable thinking tokens.

[Standard pricing example](https://ai.google.dev/gemini-api/docs/pricing) for Gemini 2.5 Flash-Lite, if available, in USD per million tokens, checked 18 December 2026

| Text, images and video in | Audio in | Output |
|---|---|---|
| $0.10 | $0.30 | $0.40 |

100,000 video/text tokens and 5,000 output tokens with no audio would cost **$0.012** on that paid tariff. This is illustrative, independent of the CLI default gemini-2.5-flash. Check live model availability and rates before release. Never infer free eligibility from a valid key. Show model, clip count, duration and estimated paid range before sending. If rates or usage are unknown, say “Cost unknown” and link to pricing. Show reported token totals after analysis. Retries can add cost.

## From folder to finished batch

| Existing control | Desktop behavior |
|---|---|
| Input directory, --extensions | Drop or browse a folder. List eligible and skipped files locally. Default to MP4, MOV, AVI, MKV, WebM and M4V. Offer custom filters. |
| --output-dir | Suggest a Renamed subfolder for copies or links and exclude generated outputs from scans. Retain the existing move-to-folder behavior under Advanced with the same original-file warning and both paths shown. |
| --model, --max-proxy-size | Advanced options show refreshable Gemini/Gemma choices, custom model code and 20 MB default. Validate video support and explain unavailable choices. |
| --parallel, --workers | Default to one at a time. Offer simultaneous processing with four workers initially and explain quota risk. |
| --detect-slate | Optional experimental scene, shot and take detection. Show editable results. |
| --dry-run | Suggest names opens review without changing media. Users can leave after preview. Separate local scan from billable analysis. |
| Metadata and exports | Expand a clip for title, description, tags and slate fields. Keep metadata remux without re-encoding, timestamped JSON and DaVinci Resolve CSV. Show paths and Reveal buttons. |
| --restore with optional --dry-run | History or Open backup JSON shows old and current paths, metadata and conflicts before confirmation. Support legacy backups. Explain that JSON cannot replace lost video bytes. |

While running, show the current file, stage and completed count. Keep Stop and copyable diagnostics. Stop scheduling work, clean temporary files, retain completed results and offer retry for failed clips only. Review allows skipping clips, editing names with extensions locked and resolving duplicate or invalid names. Finish with saved, skipped and failed counts. Open folder and Show backup are primary recovery routes.

## History & Restore

Keep one timestamped JSON recovery record per saved batch in the current user’s local app data under Backups. Use a unique batch ID to avoid collisions. Keep records across restarts and updates, independently of the recent jobs list. Leave video folders clean by default. Offer “Also save a JSON copy beside my videos” in Settings. Preserve the CLI’s current backup location and leave existing files in place.

History lists date, folder, mode, clip count and completion status. Each entry offers **Preview restore**, **Export JSON…** and **Show in folder**. Export saves a copy to a destination the user chooses without moving the internal record. Support selecting multiple batches for export. Make export available offline even when the footage drive is disconnected. Explain that records contain file paths and metadata and may be lost if app data is erased. Recommend exporting to a separate drive for safekeeping.

Write a versioned recovery record before changing media. Save absolute paths, original metadata, intended outputs and mode, excluding credentials. Update atomically as each file succeeds. If a write fails, stop further changes and show the recovery location and retry action. After interruption, flag pending entries for inspection before undo. Never silently purge records.

Open backup JSON accepts exported and legacy records. Resolve media from recorded paths independently of the JSON location. Ask the user to locate missing folders or clarify legacy relative paths. Validate imported records and preview all affected paths before changes. Dispatch restore by mode so copies and links never pass through the legacy move-back operation.

Test restart, interrupted saves, full disk, disconnected drives, export and reimport from another folder, unknown record versions and legacy relative paths. Verify that exporting leaves the internal record intact and that restore needs no API key.

## Production sequence after design approval

1. **Protect existing behavior.** Keep the Python CLI and NiceGUI app runnable. Capture fixture tests for flags, JSON, CSV, cancellation and restore. Current process_single_video removes the source after writing even across folders. Implement copy as a separate operation with no source deletion. Verify space, permissions, unchanged sources and collision-free destinations before writing. Use temporary outputs, validate before publishing and journal each success. Never overwrite unrelated files.
2. **Prove packaging early.** Use [Tauri 2 with a static Next.js export](https://v2.tauri.app/start/frontend/nextjs/) and a [bundled sidecar](https://v2.tauri.app/develop/sidecar/) for the existing Python engine. No local Next server. Bundle FFmpeg and ffprobe after license review. Smoke-test on clean macOS, Windows and Linux machines without developer tools. Validate drag and drop, Unicode paths and native dialogs.
3. **Separate analysis from saving.** Share Python functions across CLI and desktop. Exchange versioned JSON events over standard streams via narrowly scoped native commands. Keep keys out of command arguments. Return a per-clip plan so saving edits never repeats Gemini analysis. Record each output mode in history. Copy jobs leave originals alone during recovery.
4. **Build the guided flow.** Prototype with sample data first. Test with new users who can explain charges and where originals go before clicking. Then wire real analysis, progress, settings, history and recovery.
5. **Release gate.** Run existing tests and compare desktop and CLI results on identical fixtures with mocked Gemini. Exercise quota failures, interrupted writes, duplicate names, unsupported containers, missing originals, restore preview and real restore on disposable copies. Verify copy-mode source hashes, keyboard navigation, screen readers and scaled displays. Validate signed installers on all targets before replacing the current desktop distribution.
