"use client";
import { useEffect, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open, confirm } from "@tauri-apps/plugin-dialog";
import { openUrl, revealItemInDir } from "@tauri-apps/plugin-opener";
import {
  Film,
  Link2,
  ListChecks,
  History,
  Settings2,
  ArrowRight,
  ArrowUpRight,
  Eye,
  EyeOff,
  Info,
  TriangleAlert,
  Folder,
  ChevronDown,
  Check,
  Sparkles,
  FolderOpen,
  X,
  LoaderCircle,
  RefreshCw,
  Download,
  Copy,
} from "lucide-react";
import {
  Clip,
  LocalSnapshot,
  nameIssues,
  Mode,
  Preview,
  Summary,
  RecordInfo,
  defaults,
  modes,
  samples,
  links,
  leaf,
  estimate,
} from "./model";

import { Thumb, ReviewTable } from "./Clips";
const localModels = [
  "qwen3-vl:4b-instruct",
  "qwen3-vl:4b",
  "smolvlm2-2.2b",
  "qwen3-vl:2b",
  "qwen3-vl:8b",
  "gemma3:4b",
];
const pages = [
  "Connect",
  "Choose clips",
  "Review names",
  "History",
  "Settings",
];
const icons = [Link2, Film, ListChecks, History, Settings2];
const send = <T,>(action: string, options: object = {}) =>
  invoke<T>("execute", { job: { action, ...options } });
const pick = async (directory = true) =>
  open({
    directory,
    multiple: false,
    filters: directory
      ? undefined
      : [{ name: "Recovery record", extensions: ["json"] }],
  });
function External({
  to,
  children,
}: {
  to: keyof typeof links;
  children: React.ReactNode;
}) {
  return (
    <a
      href={links[to]}
      target="_blank"
      rel="noreferrer"
      onClick={(e) => {
        if (isTauri()) {
          e.preventDefault();
          void openUrl(links[to]);
        }
      }}
    >
      {children}
      <ArrowUpRight size={16} />
    </a>
  );
}
function Sheet({
  children,
  close,
}: {
  children: React.ReactNode;
  close: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
    >
      {children}
    </dialog>
  );
}
export default function App() {
  const [page, go] = useState(0),
    [cfg, configure] = useState(defaults),
    [ready, setReady] = useState(false);
  const [key, setKey] = useState(""),
    [uid, setUid] = useState(""),
    [accounts, setAccounts] = useState<Record<string, string>>({}),
    [legacy, setLegacy] = useState(0),
    [remember, setRemember] = useState(false),
    [show, setShow] = useState(false),
    [connected, connect] = useState(false),
    [models, setModels] = useState<Record<string, string>>({});
  const [clips, setClips] = useState<Clip[]>([]),
    [skipped, setSkipped] = useState<string[]>([]),
    [folder, setFolder] = useState(""),
    [dest, setDest] = useState(""),
    [mode, setMode] = useState<Mode>("copy"),
    [demo, setDemo] = useState(false);
  const [canStop, allowStop] = useState(false);
  const [busy, setBusy] = useState(""),
    [log, setLog] = useState<string[]>([]),
    [message, tell] = useState(""),
    [modal, setModal] = useState(""),
    [summary, setSummary] = useState<Summary>(),
    [history, setHistory] = useState<RecordInfo[]>([]),
    [marked, mark] = useState<string[]>([]),
    [preview, setPreview] = useState<Preview>(),
    [path, setPath] = useState(""),
    [base, setBase] = useState("");
  const running = useRef(false),
    drop = useRef<(p: string) => void>(() => {});
  const selected = clips.filter((c) => c.selected),
    valid = selected.filter((c) => c.meta),
    pending = selected.filter((c) => !c.meta),
    destructive = mode === "rename" || mode === "move";
  const close = () => setModal("");
  const duration = Math.round(selected.reduce((t, c) => t + c.duration, 0));
  const issues = nameIssues(valid);
  const tokens = clips.reduce((t, c) => t + (c.tokens ?? 0), 0);
  const count = selected.length + " clip" + (selected.length === 1 ? "" : "s");
  const destination = mode === "rename" ? folder : dest || folder + "/Renamed";
  const opts = {
    ...cfg,
    workers: cfg.parallel ? cfg.workers : 1,
    folder,
    dest,
    mode,
  };
  const [provider, setProvider] = useState("local");
  const [localModel, setLocalModel] = useState(localModels[0]);
  const [providerKey, setProviderKey] = useState("");
  const local = provider === "local";
  const google = provider === "google";
  const [snapshot, setSnapshot] = useState<LocalSnapshot>();
  const [external, setExternal] = useState(false);
  const [setupError, setupTell] = useState("");
  const managed = local && !external;
  const blocked = managed && (!snapshot?.active || !!snapshot.stage);
  useEffect(() => {
    if (!isTauri()) return;
    setExternal(localStorage.getItem("runtime") === "external");
    let live = true;
    let timer: number;
    async function refresh() {
      try {
        const next = await invoke<LocalSnapshot>("list_local_models");
        if (live) setSnapshot(next);
      } catch (e) {
        if (live) setupTell(String(e));
      }
      if (live) timer = window.setTimeout(refresh, 600);
    }
    void refresh();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, []);
  async function manage(action: string) {
    if (!snapshot) return;
    setupTell("");
    try {
      await invoke("manage_model", { id: snapshot.id, action });
      setSnapshot(await invoke<LocalSnapshot>("list_local_models"));
    } catch (e) {
      setupTell(String(e));
    }
  }
  const model = managed
    ? "smolvlm2-2.2b"
    : local
      ? localModel
      : google
        ? cfg.model
        : provider;
  function switchProvider(next: string) {
    setProvider(next);
    localStorage.setItem("selectedProvider", next);
    setProviderKey("");
    connect(false);
  }
  const auth = { key: uid ? "" : key.trim(), uid };
  const progress = (s: string) => {
    if (!running.current) return;
    setBusy(s);
    setLog((l) => [...l.slice(-99), s]);
  };
  async function task(label: string, fn: () => Promise<void>) {
    if (running.current) return;
    if (!isTauri()) {
      tell(
        "Open the desktop app for local files and Google access. You can try sample clips here.",
      );
      return;
    }
    running.current = true;
    allowStop(
      [
        "Checking clips",
        "Checking destination",
        "Preparing recovery log",
        "Restoring files",
      ].includes(label),
    );
    tell("");
    setLog([label]);
    setBusy(label);
    try {
      await fn();
    } catch (e) {
      tell(String(e));
      setLog((l) => [...l, String(e)]);
    } finally {
      setBusy("");
      running.current = false;
    }
  }
  useEffect(() => {
    if (message) document.querySelector("main")?.scrollTo({ top: 0 });
  }, [message]);
  useEffect(() => {
    const cached = localStorage.getItem("preferences");
    if (cached) configure({ ...defaults, ...JSON.parse(cached) });
    const savedModel = localStorage.getItem("localModel");
    if (savedModel && localModels.includes(savedModel))
      setLocalModel(savedModel);
    setReady(true);
    if (!isTauri()) return;
    const events = [
      listen<string>("progress", (e) => progress(e.payload)),
      getCurrentWebview().onDragDropEvent((e) => {
        if (e.payload.type === "drop") drop.current(e.payload.paths[0]);
      }),
    ];
    void send<{ accounts: Record<string, string>; legacy: number }>("accounts")
      .then((r) => {
        setAccounts(r.accounts);
        setLegacy(r.legacy);
        const active = localStorage.getItem("active");
        if (
          localStorage.getItem("selectedProvider") === "google" &&
          active &&
          r.accounts[active] &&
          !running.current
        ) {
          setProvider("google");
          setUid(active);
          connect(true);
          go(1);
        }
      })
      .catch((e) => tell(String(e)));
    return () => events.forEach((p) => void p.then((off) => off()));
  }, []);
  useEffect(() => {
    if (ready) localStorage.setItem("preferences", JSON.stringify(cfg));
  }, [cfg, ready]);
  function change(p: Partial<typeof defaults>) {
    configure((c) => ({ ...c, ...p }));
  }
  function edit(i: number, p: Partial<Clip>) {
    setClips((list) => list.map((c, j) => (i === j ? { ...c, ...p } : c)));
  }
  function navigate(n: number) {
    tell("");
    go(n);
    if (n === 1 && summary) setSummary(undefined);
    if (n === 3)
      void task("Opening history", async () => {
        setHistory(await send<RecordInfo[]>("history"));
        mark([]);
      });
  }
  function reset() {
    setFolder("");
    setDest("");
    setMode("copy");
    setClips([]);
    setDemo(false);
    setSkipped([]);
    setSummary(undefined);
    tell("");
  }
  function example() {
    reset();
    setDemo(true);
    setFolder("Cornwall");
    setClips(samples);
    go(1);
  }
  function scan(p: string) {
    void task("Checking clips", async () => {
      const r = await send<{
        folder: string;
        clips: Clip[];
        skipped: string[];
      }>("scan", { folder: p, extensions: cfg.extensions });
      reset();
      setFolder(r.folder);
      setClips(r.clips.map((c) => ({ ...c, selected: true })));
      setSkipped(r.skipped);
      go(1);
      if (!r.clips.length)
        tell("No readable clips found. Check file types in Advanced options.");
    });
  }
  drop.current = (p) => {
    if (page === 1 && !modal && !busy && connected && !clips.length) scan(p);
  };
  function test(legacyIndex?: number, refresh = false) {
    void task("Checking model access", async () => {
      const r = await send<{
        models: Record<string, string>;
        uid: string;
        accounts: Record<string, string>;
      }>("connect", {
        ...auth,
        remember: remember || legacyIndex !== undefined,
        legacy: legacyIndex,
      });
      setProvider("google");
      localStorage.setItem("selectedProvider", "google");
      setModels(r.models);
      setAccounts(r.accounts);
      setUid(r.uid || "");
      if (r.uid) setKey("");
      localStorage.setItem("active", r.uid || "");
      connect(true);
      if (!r.models[cfg.model])
        change({
          model: r.models["gemini-2.5-flash-lite"]
            ? "gemini-2.5-flash-lite"
            : Object.keys(r.models).find(
                (k) => k.includes("flash") && !/image|audio|tts/.test(k),
              ) || Object.keys(r.models)[0],
        });
      if (!refresh) {
        if (demo) reset();
        go(1);
      } else tell("Model list updated.");
    });
  }
  async function analyse() {
    close();
    await task("Checking destination", async () => {
      const results = await send<Partial<Clip>[]>("analyse", {
        ...(google ? auth : local ? {} : { providerKey: providerKey.trim() }),
        ...opts,
        model,
        managed,
        rows: pending.map(({ path, stamp }) => ({ path, stamp })),
      });
      setClips((list) =>
        list.map((c) => ({ ...c, ...results.find((r) => r.path === c.path) })),
      );
      go(2);
      if (results.length < pending.length)
        tell("Stopped. Completed suggestions are ready to review.");
    });
  }
  function save() {
    close();
    if (demo) {
      setModal("demo");
      return;
    }
    void task("Preparing recovery log", async () => {
      const result = await send<Summary>("save", {
        ...opts,
        confirmed: destructive,
        rows: valid.map(({ path, stamp, meta }) => ({ path, stamp, meta })),
      });
      setSummary(result);
      setMode("copy");
      setClips(
        clips.filter(
          (c) => result.remaining.includes(c.path) || (c.selected && !c.meta),
        ),
      );
      setDest("");
    });
  }
  function inspect(file: string, relative = "") {
    setPath(file);
    setBase(relative);
    setPreview(undefined);
    void task("Checking recovery record", async () => {
      const data = await send<Preview>("preview", {
        path: file,
        base: relative,
      });
      setPreview(data);
      setModal("restore");
    });
  }
  function restore() {
    close();
    void task("Restoring files", async () => {
      const n = await send<number>("restore", { path, base, preview });
      tell(n + " item(s) restored.");
      setPreview(undefined);
    });
  }
  async function exportLogs(paths: string[]) {
    const out = await pick();
    if (out)
      void task("Exporting records", async () => {
        const n = await send<number>("export", { paths, dest: out });
        tell("Exported " + n + " record(s) to " + out);
      });
  }
  const externalPicker = (
    <label>
      Local model
      <select
        value={localModel}
        onChange={(e) => {
          setLocalModel(e.target.value);
          localStorage.setItem("localModel", e.target.value);
        }}
      >
        {localModels.map((code) => (
          <option key={code} value={code}>
            {code === "smolvlm2-2.2b"
              ? "SmolVLM2 2.2B · llama.cpp"
              : code + " · Ollama"}
          </option>
        ))}
      </select>
      <small>
        {localModel === "smolvlm2-2.2b"
          ? "Start llama.cpp in Terminal"
          : "Start Ollama and download once in Terminal"}
      </small>
      <code>
        {localModel === "smolvlm2-2.2b"
          ? "llama-server -hf ggml-org/SmolVLM2-2.2B-Instruct-GGUF:Q4_K_M --port 18081 -c 8192"
          : "ollama pull " + localModel}
      </code>
    </label>
  );
  function chooseRuntime(value: boolean) {
    setExternal(value);
    localStorage.setItem("runtime", value ? "external" : "managed");
    localStorage.setItem("selectedProvider", "local");
  }
  const m = snapshot;
  const gb = (n: number) => (n / 1e9).toFixed(2) + " GB";
  const needed = m
    ? Math.max(0, m.downloadBytes - m.downloaded) + 256000000
    : 0;
  const localPicker = (
    <div>
      <label>
        <input
          type="radio"
          checked={!external}
          onChange={() => chooseRuntime(false)}
        />{" "}
        SmolVLM2 2.2B Instruct · 1.71 GB
      </label>
      {!external && m && (
        <>
          <p>Visual only · Best for simple shots. May miss motion or cuts.</p>
          <small>
            {m.repository} · {m.revision.slice(0, 8)} · {gb(m.free)} free
          </small>
          {!m.available ? (
            <p>
              Managed setup requires the Apple Silicon build with llama.cpp.
            </p>
          ) : m.stage ? (
            <div>
              <p>
                {m.stage}{" "}
                {m.stage.startsWith("Downloading") &&
                  gb(m.downloaded) + " / " + gb(m.downloadBytes)}
              </p>
              <progress value={m.downloaded} max={m.downloadBytes} />
              {m.stage.startsWith("Downloading") && (
                <button onClick={() => manage("pause")}>Pause</button>
              )}
            </div>
          ) : m.installed || m.damaged ? (
            <div>
              {m.damaged ? (
                <p>Incomplete installation. Remove it and download again.</p>
              ) : m.loaded && m.active ? (
                <strong>Ready · In use</strong>
              ) : (
                <button onClick={() => manage("activate")}>
                  {m.active ? "Start model" : "Use model"}
                </button>
              )}
              <button
                onClick={async () => {
                  if (await confirm("Remove 1.71 GB of SmolVLM files?"))
                    void manage("remove");
                }}
              >
                Remove
              </button>
            </div>
          ) : (
            <div>
              <p>{gb(needed)} needed including temporary free space.</p>
              <button
                className="primary"
                disabled={m.free < needed}
                onClick={async () => {
                  if (
                    await confirm(
                      "Download and verify " +
                        m.downloadBytes.toLocaleString() +
                        " bytes total in " +
                        m.location +
                        "? Visual only.",
                    )
                  )
                    void manage("install");
                }}
              >
                {m.downloaded ? "Resume" : "Download & use"}
              </button>
              {!!m.downloaded && (
                <button
                  onClick={async () => {
                    if (await confirm("Delete the partial download?"))
                      void manage("cancel");
                  }}
                >
                  Cancel download
                </button>
              )}
            </div>
          )}
        </>
      )}
      {setupError && <p role="alert">{setupError}</p>}
      <details open={external}>
        <summary>Advanced · External runtime</summary>
        <label>
          <input
            type="radio"
            checked={external}
            onChange={() => chooseRuntime(true)}
          />{" "}
          Use my own server
        </label>
        {external && externalPicker}
      </details>
    </div>
  );
  const advanced = (
    <details className="advanced">
      <summary>Advanced options</summary>
      <div className="grid">
        {local ? (
          localPicker
        ) : !google ? (
          <strong>{model}</strong>
        ) : (
          <>
            <label>
              Model
              <input
                list="models"
                value={cfg.model}
                onChange={(e) => change({ model: e.target.value })}
              />
              <datalist id="models">
                {Object.entries(models).map(([code, title]) => (
                  <option key={code} value={code}>
                    {title}
                  </option>
                ))}
              </datalist>
            </label>
            <button disabled={!connected} onClick={() => test(undefined, true)}>
              <RefreshCw /> Refresh models
            </button>
          </>
        )}
        <label>
          File types · applies to next scan
          <input
            value={cfg.extensions}
            onChange={(e) => change({ extensions: e.target.value })}
          />
        </label>
        {google && (
          <label>
            Preview size target (MB)
            <input
              type="number"
              min="1"
              max="2000"
              value={cfg.proxy}
              onChange={(e) => change({ proxy: +e.target.value })}
            />
          </label>
        )}
        <label>
          <input
            type="checkbox"
            checked={cfg.slate}
            onChange={(e) => change({ slate: e.target.checked })}
          />{" "}
          Detect clapperboards (experimental)
        </label>
        {!local && (
          <label>
            <input
              type="checkbox"
              checked={cfg.parallel}
              onChange={(e) => change({ parallel: e.target.checked })}
            />{" "}
            Process simultaneously
          </label>
        )}
        {!local && cfg.parallel && (
          <label>
            Workers (uses quota faster)
            <input
              type="number"
              min={1}
              max={16}
              value={cfg.workers}
              onChange={(e) => change({ workers: +e.target.value })}
            />
          </label>
        )}
        {clips.length > 0 && (
          <label>
            <input
              type="checkbox"
              checked={mode === "move"}
              onChange={(e) => setMode(e.target.checked ? "move" : "copy")}
            />{" "}
            Move and rename originals
          </label>
        )}
      </div>
    </details>
  );
  return (
    <div className={"shell " + (cfg.simple ? "simple" : "")}>
      <aside>
        <div className="brand">
          <Film size={43} />
          Smart Video Rename
        </div>
        <nav>
          {pages.map((label, i) => {
            const Icon = icons[i];
            return (
              <button
                key={label}
                aria-current={page === i ? "step" : undefined}
                disabled={
                  i === 2 && !clips.some((c) => c.meta || c.error) && !summary
                }
                onClick={() => navigate(i)}
              >
                <Icon />
                {label}
              </button>
            );
          })}
        </nav>
      </aside>
      <main key={page} className={page === 1 && clips.length ? "loaded" : ""}>
        {message && (
          <div className="notice" role="alert">
            <Info />
            {message}
            <button aria-label="Dismiss" onClick={() => tell("")}>
              <X />
            </button>
          </div>
        )}
        {page === 0 && (
          <>
            <h1>
              <Sparkles className="star" />
              Choose AI provider
            </h1>
            <label>
              Analysis service
              <select
                value={provider}
                onChange={(e) => switchProvider(e.target.value)}
              >
                <option value="local">On this device</option>
                <option value="google">Google Gemini</option>
                <option value="gpt-6-luna">OpenAI · GPT-6 Luna</option>
                <option value="claude-haiku-5-5">
                  Anthropic · Claude Haiku 5.5
                </option>
              </select>
            </label>
            {!google ? (
              <>
                <p className="lead">
                  {local
                    ? "Analyse frames on this device without an API key. Speech is not analysed."
                    : "API billing applies. Your key stays in memory for this session."}
                </p>
                <div className="panel">
                  {local ? (
                    localPicker
                  ) : (
                    <label>
                      {provider === "gpt-6-luna" ? "OpenAI" : "Anthropic"} API
                      key
                      <input
                        type="password"
                        autoComplete="off"
                        value={providerKey}
                        onChange={(e) => {
                          setProviderKey(e.target.value);
                          connect(false);
                        }}
                      />
                    </label>
                  )}
                </div>
                <footer>
                  <button
                    className="primary"
                    disabled={!local && !providerKey.trim()}
                    onClick={() => {
                      if (demo) reset();
                      localStorage.setItem("selectedProvider", provider);
                      connect(true);
                      go(1);
                    }}
                  >
                    {blocked ? "Choose clips during setup" : "Continue"}{" "}
                    <ArrowRight />
                  </button>
                  <button className="text" onClick={example}>
                    Try sample clips <ArrowRight />
                  </button>
                </footer>
              </>
            ) : (
              <>
                <p className="lead">
                  Google analyses smaller copies of your clips.
                </p>
                <div className="steps">
                  <div>
                    <b>1</b>
                    <External to="studio">Open Google AI Studio</External>
                  </div>
                  <div>
                    <b>2</b>
                    <section>
                      <strong>Create an API key</strong>
                      <small>
                        Sign in, choose a project, then copy your key.{" "}
                        <External to="keys">Step-by-step guide</External>
                      </small>
                    </section>
                  </div>
                  <div>
                    <b>3</b>
                    <section>
                      <strong>Paste your key</strong>
                      {Object.keys(accounts).length > 0 && (
                        <select
                          aria-label="Saved keys"
                          value={uid}
                          onChange={(e) => {
                            setUid(e.target.value);
                            setKey("");
                            connect(false);
                          }}
                        >
                          <option value="">Use another key</option>
                          {Object.entries(accounts).map(([id, title]) => (
                            <option key={id} value={id}>
                              {title}
                            </option>
                          ))}
                        </select>
                      )}
                      {!uid && (
                        <>
                          <div className="password">
                            <input
                              aria-label="API key"
                              autoComplete="off"
                              type={show ? "text" : "password"}
                              placeholder="Your Google API key"
                              value={key}
                              onChange={(e) => {
                                setKey(e.target.value);
                                connect(false);
                              }}
                            />
                            <button
                              aria-label="Toggle key visibility"
                              onClick={() => setShow(!show)}
                            >
                              {show ? <EyeOff /> : <Eye />}
                            </button>
                          </div>
                          <label>
                            <input
                              type="checkbox"
                              checked={remember}
                              onChange={(e) => setRemember(e.target.checked)}
                            />{" "}
                            Remember in my system keychain
                          </label>
                        </>
                      )}
                    </section>
                  </div>
                </div>
                <div className="panel row">
                  <Info />
                  <section>
                    <strong>Free within limits</strong>
                    <small>
                      Paid projects are billed by token. No Gemini subscription
                      needed.
                    </small>
                  </section>
                  <External to="pricing">View pricing</External>
                </div>
                <footer>
                  <button
                    className="primary"
                    disabled={!uid && !key.trim()}
                    onClick={() => test()}
                  >
                    <Sparkles /> Test connection
                  </button>
                  <button className="text" onClick={example}>
                    Try sample clips <ArrowRight />
                  </button>
                </footer>
              </>
            )}
          </>
        )}
        {page === 1 && (
          <>
            {!clips.length ? (
              <>
                <h1>Choose your clips</h1>
                <p className="lead">
                  Scan a folder on this computer. Nothing is uploaded yet.
                </p>
                <div className="drop">
                  <div className="prints">
                    {samples.map((c) => (
                      <Thumb clip={c} key={c.path} />
                    ))}
                  </div>
                  <h2>Drop a video folder here</h2>
                  {connected ? (
                    <button
                      className="primary"
                      onClick={async () => {
                        const p = await pick();
                        if (p) scan(p);
                      }}
                    >
                      <FolderOpen /> Choose folder
                    </button>
                  ) : (
                    <div className="row">
                      <button className="primary" onClick={() => go(0)}>
                        Choose AI provider
                      </button>
                      <button onClick={example}>Try sample clips</button>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <>
                <div className="row">
                  <h1>{leaf(folder)}</h1>
                  {!demo && (
                    <button onClick={() => go(0)}>
                      {blocked ? m?.stage || "Finish model setup" : model}
                    </button>
                  )}
                  <button className="end" onClick={reset}>
                    Change folder
                  </button>
                </div>
                <p className="lead">
                  {count} · {duration} seconds{" "}
                  {demo
                    ? "· Offline sample"
                    : "· " +
                      Math.ceil(
                        selected.reduce((s, c) => s + c.size, 0) / 1048576,
                      ) +
                      " MB"}
                </p>
                <div className="strip">
                  {clips.slice(0, 3).map((c) => (
                    <Thumb key={c.path} clip={c} />
                  ))}
                </div>
                <details>
                  <summary>
                    Choose files · {selected.length} of {clips.length} selected
                  </summary>
                  {clips.map((c, i) => (
                    <label key={c.path}>
                      <input
                        type="checkbox"
                        checked={c.selected}
                        onChange={(e) =>
                          edit(i, { selected: e.target.checked })
                        }
                      />
                      {c.name}
                    </label>
                  ))}
                </details>
                <h2>How should we save them?</h2>
                {(Object.keys(modes) as Mode[])
                  .filter((k) => k !== "move" || mode === k)
                  .map((k) => (
                    <label
                      className={"choice " + (mode === k ? "chosen" : "")}
                      key={k}
                    >
                      <input
                        name="mode"
                        type="radio"
                        checked={mode === k}
                        onChange={() => setMode(k)}
                      />
                      <section>
                        <strong>{modes[k][0]}</strong>
                        <small>{modes[k][1]}</small>
                      </section>
                      {(k === "rename" || k === "move") && (
                        <TriangleAlert className="amber" />
                      )}
                    </label>
                  ))}
                {destructive && (
                  <p className="warning">
                    This changes original files. Editing projects may lose their
                    links. Make a separate backup first.
                  </p>
                )}
                {mode === "link" && (
                  <p>
                    Moving or deleting originals can break links. Edits through
                    links affect originals. Metadata goes in JSON and CSV only.
                  </p>
                )}
                <footer>
                  {mode !== "rename" && (
                    <button
                      className="destination"
                      disabled={demo}
                      title={destination}
                      onClick={async () => {
                        const p = await pick();
                        if (p) setDest(p);
                      }}
                    >
                      <Folder />
                      {dest ? leaf(dest) : leaf(folder) + " / Renamed"}
                      <ChevronDown />
                    </button>
                  )}
                  <button
                    className="primary end"
                    disabled={
                      !selected.length ||
                      (!demo &&
                        ((google &&
                          (!/^(gemini-|gemma-)/.test(cfg.model) ||
                            cfg.proxy < 1 ||
                            cfg.proxy > 2000)) ||
                          !connected ||
                          (blocked && !!pending.length)))
                    }
                    onClick={() =>
                      pending.length ? setModal("analyse") : go(2)
                    }
                  >
                    {pending.length ? "Suggest names" : "Review names"}
                    <ArrowRight />
                  </button>
                </footer>
                {!demo && <small>{destination}</small>}
              </>
            )}
            {!!skipped.length && (
              <details>
                <summary>{skipped.length} skipped files</summary>
                {skipped.join(", ")}
              </details>
            )}
            {!demo && advanced}
          </>
        )}
        {page === 2 &&
          (summary ? (
            <>
              <h1>
                {summary.count === summary.total
                  ? "Batch complete"
                  : "Batch incomplete"}
              </h1>
              <p className="lead">
                {summary.count} of {summary.total} saved in {summary.folder}
              </p>
              {summary.warnings.map((s, i) => (
                <p className="warning" key={i}>
                  {s}
                </p>
              ))}
              <div className="panel">
                Recovery record saved in History.{" "}
                {summary.count > 0 &&
                  "Look for the Resolve CSV in your output folder."}
              </div>
              <footer>
                {clips.length > 0 && (
                  <button
                    onClick={() => {
                      setSummary(undefined);
                      go(1);
                    }}
                  >
                    Review remaining clips
                  </button>
                )}
                <button onClick={() => revealItemInDir(summary.folder)}>
                  Show folder
                </button>
                <button onClick={() => navigate(3)}>View history</button>
                <button
                  className="primary"
                  onClick={() => {
                    reset();
                    go(1);
                  }}
                >
                  New batch
                </button>
              </footer>
            </>
          ) : (
            <>
              <h1>Review names</h1>
              <p className="lead">
                {demo ? "Sample only · " : ""}
                {modes[mode][0]} · {destination}
              </p>
              <ReviewTable
                clips={clips}
                setClips={setClips}
                edit={edit}
                issues={issues}
              />
              <small>
                {valid.length} of {clips.length} ready{" "}
                {tokens
                  ? "· " + tokens.toLocaleString() + " reported tokens"
                  : ""}
              </small>
              <footer>
                <button onClick={() => go(1)}>Back</button>
                {!!pending.length && (
                  <button
                    disabled={blocked || !connected}
                    onClick={() => setModal("analyse")}
                  >
                    Analyse remaining ({pending.length})
                  </button>
                )}
                <button
                  className="primary end"
                  disabled={!valid.length || issues.size > 0}
                  onClick={() => (destructive ? setModal("warning") : save())}
                >
                  {mode === "link"
                    ? "Create " +
                      valid.length +
                      (valid.length === 1 ? " link" : " links")
                    : mode === "copy"
                      ? "Save " +
                        valid.length +
                        (valid.length === 1 ? " copy" : " copies")
                      : mode === "move"
                        ? "Move originals…"
                        : "Rename originals…"}
                </button>
              </footer>
            </>
          ))}
        {page === 3 && (
          <>
            <h1>History &amp; Restore</h1>
            <p className="lead">
              Recovery records contain names and metadata. Keep a separate copy
              of your footage.
            </p>
            <div className="row">
              <button
                onClick={async () => {
                  const p = await pick(false);
                  if (p) inspect(p);
                }}
              >
                <FolderOpen />
                Open backup JSON
              </button>
              <button
                disabled={!marked.length}
                onClick={() => exportLogs(marked)}
              >
                <Download />
                Export selected ({marked.length})
              </button>
            </div>
            {message.includes("base folder") && (
              <button
                onClick={async () => {
                  const dir = await pick();
                  if (dir) inspect(path, dir);
                }}
              >
                Locate base folder
              </button>
            )}
            {!history.length && !busy && (
              <div className="panel">
                Your saved batches will appear here. Export records before
                clearing app data.
              </div>
            )}
            {history.map((h) => (
              <div className="panel" key={h.path}>
                <div className="row">
                  <input
                    type="checkbox"
                    aria-label={"Select " + h.path}
                    checked={marked.includes(h.path)}
                    onChange={(e) =>
                      mark(
                        e.target.checked
                          ? [...marked, h.path]
                          : marked.filter((p) => p !== h.path),
                      )
                    }
                  />
                  <section>
                    <strong>{h.folder}</strong>
                    <small>
                      {h.date ? new Date(h.date).toLocaleString() : ""} ·{" "}
                      {h.mode} · {h.count}/{h.total} saved
                    </small>
                  </section>
                </div>
                <div className="actions">
                  <button onClick={() => inspect(h.path)}>
                    Preview restore
                  </button>
                  <button onClick={() => exportLogs([h.path])}>
                    Export JSON
                  </button>
                  <button onClick={() => revealItemInDir(h.path)}>
                    Show in folder
                  </button>
                </div>
              </div>
            ))}
          </>
        )}
        {page === 4 && (
          <>
            <h1>Settings</h1>
            {local && (
              <>
                <h2>Local models</h2>
                {localPicker}
              </>
            )}
            <h2>Files and appearance</h2>
            <label>
              <input
                type="checkbox"
                checked={cfg.secondary}
                onChange={(e) => change({ secondary: e.target.checked })}
              />{" "}
              Also save a JSON copy beside my videos
            </label>
            <label>
              <input
                type="checkbox"
                checked={cfg.simple}
                onChange={(e) => change({ simple: e.target.checked })}
              />{" "}
              Simplify glass effects
            </label>
            <h2>Google access</h2>
            <p>
              Keys are stored in your system keychain only when you choose
              Remember.
            </p>
            {Object.entries(accounts).map(([id, name]) => (
              <div key={id} className="row">
                {name}
                {uid === id && <Check />}
                <button
                  onClick={() => {
                    switchProvider("google");
                    setUid(id);
                    setKey("");
                    connect(false);
                    go(0);
                  }}
                >
                  Use key
                </button>
                <button
                  onClick={() =>
                    task("Removing key", async () => {
                      setAccounts(await send("forget", { uid: id }));
                      if (id === uid) {
                        setUid("");
                        connect(false);
                        localStorage.removeItem("active");
                      }
                    })
                  }
                >
                  Forget
                </button>
              </div>
            ))}
            {Array.from({ length: legacy }, (_, i) => (
              <button key={i} onClick={() => test(i)}>
                Copy old app key {i + 1} into keychain
              </button>
            ))}
            <button
              onClick={() => {
                switchProvider("google");
                setUid("");
                setKey("");
                localStorage.removeItem("active");
                connect(false);
                go(0);
              }}
            >
              Use a new key
            </button>
            <div className="panel">
              <strong>Tokens and billing</strong>
              <p>
                Tokens measure how much Google processes and generates,
                including the video, audio, prompt and response. Eligible
                projects have limited free usage. Paid usage depends on the
                model, including thinking tokens. Local review, export and
                restore are free.
              </p>
              <p>
                Example for Gemini 2.5 Flash-Lite at standard paid rates per
                million tokens (USD) · $0.10 video or text, $0.30 audio, $0.40
                output. Verify current rates before use.
              </p>
              <div className="actions">
                <External to="billing">Billing</External>
                <External to="pricing">Pricing</External>
                <External to="quota">Usage limits</External>
              </div>
            </div>
            {advanced}
          </>
        )}
        {log.length > 0 && !busy && (
          <details className="log">
            <summary>Activity</summary>
            <pre>{log.join("\n")}</pre>
            <button
              onClick={() =>
                navigator.clipboard.writeText(log.join("\n")).then(
                  () => tell("Activity copied."),
                  () => tell("Select the activity text to copy it."),
                )
              }
            >
              <Copy />
              Copy activity
            </button>
          </details>
        )}
      </main>
      {busy && (
        <Sheet close={() => {}}>
          <LoaderCircle className="spin" />
          <h2 aria-live="polite">{busy}</h2>
          {canStop && (
            <button
              onClick={() => {
                allowStop(false);
                void invoke("stop");
                setBusy("Stopping after current files…");
              }}
            >
              Stop after current files
            </button>
          )}
        </Sheet>
      )}
      {modal === "analyse" && (
        <Sheet close={close}>
          {!google ? (
            <>
              <h2>
                Analyse {pending.length}{" "}
                {pending.length === 1 ? "clip" : "clips"} with {model}?
              </h2>
              <p>
                {local
                  ? "Frames go to the local model server on this device. No cloud fallback."
                  : "Frames will be sent to " +
                    (model === "gpt-6-luna" ? "OpenAI" : "Anthropic") +
                    ". API charges apply even if you discard suggestions."}
              </p>
              {!local && (
                <p>
                  Example batch cost: US${(pending.length * 0.0006).toFixed(4)}{" "}
                  at 5,000 input and 200 output tokens per clip ($0.10 and $0.50
                  per million). Actual usage and rates can vary.
                </p>
              )}
              <p>
                Audio is transcribed locally. Whisper may download its model on
                first use.
              </p>
            </>
          ) : (
            <>
              <h2>
                Send {pending.length} {pending.length === 1 ? "clip" : "clips"}{" "}
                to Google?
              </h2>
              <p>
                {cfg.model.startsWith("gemma-")
                  ? "Sends frames only."
                  : "Sends smaller videos" +
                    (pending.some((c) => c.audio) ? " with audio" : "") +
                    "."}{" "}
                Previewing suggestions uses tokens even if you never save.
              </p>
              <p>
                {cfg.model} · {estimate(cfg.model, pending)}
              </p>
              <p>
                Free usage has limits. Paid projects can be charged immediately.
                Google may use unpaid submissions to improve products where
                applicable.
              </p>
              <div className="actions">
                <External to="billing">Check billing</External>
                <External to="pricing">Pricing</External>
                <External to="terms">Data terms</External>
              </div>
            </>
          )}
          <footer>
            <button onClick={close}>Cancel</button>
            <button className="primary" onClick={analyse}>
              {local ? "Analyse locally" : "Send and analyse"}
            </button>
          </footer>
        </Sheet>
      )}
      {modal === "warning" && (
        <Sheet close={close}>
          <TriangleAlert className="amber big" />
          <h2>
            {mode === "move" ? "Move" : "Rename"} {valid.length}{" "}
            {valid.length === 1 ? "original" : "originals"}?
          </h2>
          <p>
            Names and metadata will change. No copies will be kept. Links in
            editing projects may break.
          </p>
          <small>
            {folder}
            {mode === "move" ? " → " + destination : ""}
          </small>
          <p>A restore log cannot replace lost footage.</p>
          <footer>
            <button autoFocus onClick={close}>
              Cancel
            </button>
            <button className="danger" onClick={save}>
              {mode === "move" ? "Move" : "Rename"} originals
            </button>
          </footer>
        </Sheet>
      )}
      {modal === "demo" && (
        <Sheet close={close}>
          <h2>Sample complete</h2>
          <p>
            You reviewed {valid.length} sample clips. No files changed and no
            tokens were used.
          </p>
          <footer>
            <button onClick={close}>Back</button>
            <button
              className="primary"
              onClick={() => {
                close();
                reset();
                go(connected ? 1 : 0);
              }}
            >
              Use my clips
            </button>
          </footer>
        </Sheet>
      )}
      {modal === "restore" && preview && (
        <Sheet close={close}>
          <h2>Preview restore</h2>
          <p>
            {preview.mode === "link"
              ? "Remove these links only."
              : preview.mode === "copy"
                ? "Your originals are unchanged."
                : "Only restore trusted records. Listed videos will be replaced with their original names and metadata."}
          </p>
          <div className="restore">
            {preview.rows.map((r, i) => (
              <div className="panel" key={i}>
                {r.source}
                <small>
                  {preview.mode === "link" ? "Points to " : "Original · "}
                  {r.target}
                </small>
                {r.issue ? (
                  <strong>{r.issue}</strong>
                ) : (
                  <small>
                    {Object.values(r.metadata).filter(Boolean).join(" · ") ||
                      "No original metadata"}
                  </small>
                )}
              </div>
            ))}
          </div>
          <footer>
            <button autoFocus onClick={close}>
              Cancel
            </button>
            <button
              className="danger"
              disabled={!preview.rows.some((r) => !r.issue)}
              onClick={restore}
            >
              {preview.mode === "link" ? "Remove links" : "Restore originals"} (
              {preview.rows.filter((r) => !r.issue).length})
            </button>
          </footer>
        </Sheet>
      )}
    </div>
  );
}
