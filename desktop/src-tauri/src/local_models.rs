//! Pinned model metadata and integrity checks. The catalog is native-owned:
//! callers can select an ID, but cannot supply a URL, filename or checksum.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

struct FileSpec {
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
}

struct ModelSpec {
    id: &'static str,
    title: &'static str,
    repository: &'static str,
    revision: &'static str,
    context: u32,
    files: [FileSpec; 2],
}

const CATALOG: [ModelSpec; 2] = [
    ModelSpec {
        id: "qwen3-vl-4b-instruct",
        title: "Qwen3-VL 4B Instruct",
        repository: "Qwen/Qwen3-VL-4B-Instruct-GGUF",
        revision: "1cd86afb9a95c410a6038ab3b40d8b578c892266",
        context: 12288,
        files: [
            FileSpec {
                name: "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                bytes: 2497281664,
                sha256: "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
            },
            FileSpec {
                name: "mmproj-Qwen3VL-4B-Instruct-F16.gguf",
                bytes: 836180256,
                sha256: "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331",
            },
        ],
    },
    ModelSpec {
        id: "smolvlm2-2.2b-instruct",
        title: "SmolVLM2 2.2B Instruct",
        repository: "ggml-org/SmolVLM2-2.2B-Instruct-GGUF",
        revision: "1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91",
        context: 8192,
        files: [
            FileSpec {
                name: "SmolVLM2-2.2B-Instruct-Q4_K_M.gguf",
                bytes: 1112602656,
                sha256: "0cf76814555b8665149075b74ab6b5c1d428ea1d3d01c1918c12012e8d7c9f58",
            },
            FileSpec {
                name: "mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf",
                bytes: 592523200,
                sha256: "ae07ea1facd07dd3230c4483b63e8cda96c6944ad2481f33d531f79e892dd024",
            },
        ],
    },
];

#[path = "download.rs"]
mod download;
use std::{
    io::Write,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicU64, AtomicU8, Ordering::SeqCst},
        Mutex,
    },
    time::Duration,
};
use tauri::{AppHandle, Manager};
static CONTROL: AtomicU8 = AtomicU8::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static STAGE: Mutex<&str> = Mutex::new("");
static SERVER: Mutex<Option<Server>> = Mutex::new(None);
struct Server {
    child: Child,
    descriptor: Value,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
pub fn shutdown() {
    SERVER.lock().unwrap().take();
}
fn storage(_: io::Error) -> String {
    "Cannot access model files. Check storage and permissions.".into()
}
fn check_control() -> Result<(), String> {
    match CONTROL.load(SeqCst) {
        1 => Err("Paused".into()),
        2 => Err("Cancelled".into()),
        _ => Ok(()),
    }
}
fn size(p: &Path) -> Result<u64, String> {
    match fs::symlink_metadata(p) {
        Ok(m) if m.is_file() => Ok(m.len()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        _ => Err("Unexpected model file. Check storage.".into()),
    }
}
fn directory(root: &Path) -> Result<PathBuf, String> {
    let mut path = root.to_owned();
    for part in ["", CATALOG[1].id] {
        path.push(part);
        if !path.exists() {
            fs::create_dir(&path).map_err(storage)?
        }
        if !fs::symlink_metadata(&path).map_err(storage)?.is_dir() {
            return Err("Invalid model directory.".into());
        }
    }
    Ok(path)
}
fn runtime(app: &AppHandle) -> Result<PathBuf, String> {
    let engine = if cfg!(debug_assertions) {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("binaries/worker")
    } else {
        app.path()
            .resource_dir()
            .map_err(super::message)?
            .join("engine")
    };
    Ok(engine.join("llama-6780"))
}
fn supported(rt: &Path) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && rt.join("bin/llama-server").is_file()
        && rt.join("surf.jpg").is_file()
}
pub fn snapshot(root: &Path, rt: &Path) -> Result<Value, String> {
    let m = &CATALOG[1];
    let base = directory(root)?;
    let ready = base.join(m.revision);
    let installed = ready.is_dir()
        && !ready.is_symlink()
        && m.files
            .iter()
            .all(|f| size(&ready.join(f.name)) == Ok(f.bytes));
    let partial = base.join(format!("{}.partial", m.revision));
    let downloaded: u64 = m
        .files
        .iter()
        .map(|f| size(&partial.join(f.name)).unwrap_or(0))
        .sum();
    let total: u64 = m.files.iter().map(|f| f.bytes).sum();
    let stage = *STAGE.lock().unwrap();
    let active =
        installed && fs::read_to_string(base.join("active")).ok().as_deref() == Some(m.revision);
    let loaded = SERVER.try_lock().ok().is_some_and(|mut s| {
        s.as_mut()
            .is_some_and(|s| matches!(s.child.try_wait(), Ok(None)))
    });
    Ok(
        json!({"id":m.id,"title":m.title,"repository":m.repository,"revision":m.revision,"downloadBytes":total,"damaged":ready.exists()&&!installed,"installed":installed,"active":active,"loaded":loaded,"available":supported(rt),"location":base,"stage":stage,"downloaded":if stage.is_empty(){downloaded}else{BYTES.load(SeqCst)},"free":fs2::available_space(root).map_err(storage)?}),
    )
}
pub fn list(app: &AppHandle) -> Result<Value, String> {
    snapshot(&super::data(app)?.join("models"), &runtime(app)?)
}
fn ensure_dir(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        fs::create_dir(dir).map_err(storage)?
    }
    if !fs::symlink_metadata(dir).map_err(storage)?.is_dir() {
        return Err("Invalid model folder.".into());
    }
    Ok(())
}
fn install(base: &Path) -> Result<PathBuf, String> {
    let m = &CATALOG[1];
    let final_dir = base.join(m.revision);
    let staging = base.join(format!("{}.partial", m.revision));
    ensure_dir(&staging)?;
    let mut required = 256_000_000;
    for f in &m.files {
        required += f.bytes.saturating_sub(size(&staging.join(f.name))?);
    }
    if fs2::available_space(base).map_err(storage)? < required {
        return Err("Free more disk space before downloading.".into());
    }
    let mut offset = 0;
    for f in &m.files {
        *STAGE.lock().unwrap() = if offset == 0 {
            "Downloading model"
        } else {
            "Downloading vision projector"
        };
        download::fetch(&staging, f, offset)?;
        offset += f.bytes;
        BYTES.store(offset, SeqCst);
        *STAGE.lock().unwrap() = "Verifying";
        if !verify_file(&staging.join(f.name), f).map_err(storage)? {
            fs::remove_file(staging.join(f.name)).map_err(storage)?;
            return Err("Verification failed. Resume to download the damaged file again.".into());
        }
    }
    check_control()?;
    if final_dir.exists() {
        return Err("Already installed. Use the installed model.".into());
    }
    fs::rename(staging, &final_dir).map_err(storage)?;
    Ok(final_dir)
}
fn launch(rt: &Path, dir: &Path, mut worker: Command, root: &Path) -> Result<Server, String> {
    let m = &CATALOG[1];
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map_err(|_| "No local port available.")?
        .port();
    let secret = uuid::Uuid::new_v4().to_string();
    let child = Command::new(rt.join("bin/llama-server"))
        .env_clear()
        .env("LLAMA_API_KEY", &secret)
        .args([
            "--offline",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--alias",
            m.revision,
            "-c",
            &m.context.to_string(),
            "-np",
            "1",
            "-m",
        ])
        .arg(dir.join(m.files[0].name))
        .arg("--mmproj")
        .arg(dir.join(m.files[1].name))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Cannot start bundled llama.cpp.")?;
    let mut server = Server {
        child,
        descriptor: json!({"port":port,"secret":secret,"revision":m.revision}),
    };
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|_| "Cannot check model.")?;
    let url = format!("http://127.0.0.1:{port}/v1/models");
    for _ in 0..120 {
        if server.child.try_wait().map_err(storage)?.is_some() {
            return Err("Model stopped. Check available memory and retry.".into());
        }
        std::thread::sleep(Duration::from_millis(500));
        let Ok(response) = client.get(format!("http://127.0.0.1:{port}/props")).send() else {
            continue;
        };
        if response.status() != 401 {
            continue;
        }
        let Ok(response) = client.get(&url).bearer_auth(&secret).send() else {
            continue;
        };
        let Ok(info) = serde_json::from_reader::<_, Value>(response) else {
            continue;
        };
        if info["models"][0]["name"] != m.revision {
            continue;
        }
        let mut probe = worker
            .arg(root)
            .env("PYTHON_DOTENV_DISABLED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(storage)?;
        let job = json!({"action":"probe","image":rt.join("surf.jpg"),"runtime":server.descriptor});
        probe
            .stdin
            .take()
            .unwrap()
            .write_all(job.to_string().as_bytes())
            .map_err(storage)?;
        let output = probe.wait_with_output().map_err(storage)?;
        for line in output.stdout.split(|b| *b == 10) {
            if let Ok(v) = serde_json::from_slice::<Value>(line) {
                if v["result"]["filename"].is_string() {
                    #[cfg(test)]
                    println!("{}", v["result"]);
                    return Ok(server);
                }
            }
        }
        return Err("Vision check failed. Retry or reinstall SmolVLM.".into());
    }
    Err("Timed out checking the bundled model.".into())
}
#[cfg(test)]
#[test]
#[ignore = "Downloads 1.71 GB and runs the packaged engine"]
fn packaged_surf() {
    let root = PathBuf::from(std::env::var("SURF_ROOT").unwrap());
    let engine = PathBuf::from(std::env::var("SURF_ENGINE").unwrap());
    let base = directory(&root).unwrap();
    let dir = base.join(CATALOG[1].revision);
    if !dir.exists() {
        install(&base).unwrap();
    }
    for file in &CATALOG[1].files {
        assert!(verify_file(&dir.join(file.name), file).unwrap());
    }
    let server = launch(
        &engine.join("llama-6780"),
        &dir,
        Command::new(engine.join("worker")),
        &root,
    )
    .unwrap();
    let folder = root.join(uuid::Uuid::new_v4().to_string());
    fs::create_dir(&folder).unwrap();
    let clip = folder.join("sample.mp4");
    assert!(Command::new(engine.join("_internal/bin/ffmpeg"))
        .args(["-loglevel", "error", "-loop", "1", "-i"])
        .arg(engine.join("llama-6780/surf.jpg"))
        .args(["-t", "3", "-r", "8", "-pix_fmt", "yuv420p"])
        .arg(&clip)
        .status()
        .unwrap()
        .success());
    let original = fs::read(&clip).unwrap();
    let run = |job: Value| {
        let mut child = Command::new(engine.join("worker"))
            .arg(&root)
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(job.to_string().as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        let last = String::from_utf8(output.stdout).unwrap();
        let result: Value = serde_json::from_str(last.lines().last().unwrap()).unwrap();
        assert!(result["error"].is_null(), "{}", result["error"]);
        result["result"].clone()
    };
    let rows = run(json!({"action":"scan","folder":folder,"extensions":"mp4"}))["clips"].clone();
    let mut job = json!({"action":"analyse","rows":rows,"folder":folder,"mode":"copy","dest":"","model":"smolvlm2-2.2b","runtime":server.descriptor,"workers":1,"proxy":20,"slate":false});
    let result = run(job.clone());
    assert!(
        result[0]["meta"]["filename"].is_string(),
        "{}",
        result[0]["error"]
    );
    job["rows"][0]["meta"] = result[0]["meta"].clone();
    job["action"] = json!("save");
    job.as_object_mut().unwrap().remove("runtime");
    assert_eq!(run(job)["count"], 1);
    assert_eq!(original, fs::read(clip).unwrap());
    fs::remove_dir_all(folder).unwrap();
}
fn verify_file(path: &Path, spec: &FileSpec) -> io::Result<bool> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() != spec.bytes {
        return Ok(false);
    }
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hash.finalize()) == spec.sha256)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verifies_length_and_digest() {
        let path = std::env::temp_dir().join(format!("model-verify-{}", std::process::id()));
        fs::write(&path, b"abc").unwrap();
        let good = FileSpec {
            name: "fixture",
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        assert!(verify_file(&path, &good).unwrap());
        fs::write(&path, b"abd").unwrap();
        assert!(!verify_file(&path, &good).unwrap());
        fs::write(&path, b"ab").unwrap();
        assert!(!verify_file(&path, &good).unwrap());
        fs::remove_file(path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_components() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("model-symlink-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("target");
        let link = dir.join("link");
        fs::write(&target, b"abc").unwrap();
        symlink(&target, &link).unwrap();
        let spec = FileSpec {
            name: "fixture",
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        assert!(!verify_file(&link, &spec).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }
}

fn activate(app: &AppHandle, base: &Path) -> Result<Value, String> {
    let m = &CATALOG[1];
    let dir = base.join(m.revision);
    if dir.is_symlink() || !dir.is_dir() {
        return Err("Install SmolVLM first.".into());
    }
    let mut slot = SERVER.lock().unwrap();
    if let Some(server) = slot.as_mut() {
        if server.child.try_wait().map_err(storage)?.is_none() {
            return Ok(server.descriptor.clone());
        }
    }
    *slot = None;
    for file in &m.files {
        if !verify_file(&dir.join(file.name), file).map_err(storage)? {
            return Err("Model damaged. Remove and download again.".into());
        }
    }
    let server = launch(
        &runtime(app)?,
        &dir,
        super::worker(app)?,
        &super::data(app)?,
    )?;
    let record = base.join(uuid::Uuid::new_v4().to_string());
    fs::write(&record, m.revision).map_err(storage)?;
    fs::rename(record, base.join("active")).map_err(storage)?;
    let descriptor = server.descriptor.clone();
    *slot = Some(server);
    Ok(descriptor)
}
pub fn prepare(app: &AppHandle, job: &mut Value) -> Result<(), String> {
    let obj = job.as_object_mut().ok_or("Invalid request")?;
    obj.remove("runtime");
    if job["action"] == "probe" {
        return Err("Internal operation.".into());
    }
    if job["managed"] == true {
        let base = directory(&super::data(app)?.join("models"))?;
        if job["action"] != "analyse"
            || job["model"] != "smolvlm2-2.2b"
            || fs::read_to_string(base.join("active")).ok().as_deref() != Some(CATALOG[1].revision)
        {
            return Err("Finish local setup first.".into());
        }
        job["runtime"] = activate(app, &base)?;
    }
    Ok(())
}
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        *STAGE.lock().unwrap() = "";
    }
}
#[tauri::command]
pub async fn manage_model(app: AppHandle, id: String, action: String) -> Result<(), String> {
    let m = &CATALOG[1];
    if id != m.id || !supported(&runtime(&app)?) {
        return Err("Unsupported model or platform.".into());
    }
    {
        let mut stage = STAGE.lock().unwrap();
        if action == "pause" || action == "cancel" && !stage.is_empty() {
            if !stage.starts_with("Downloading") {
                return Err("Wait for verification to finish.".into());
            }
            CONTROL.store(if action == "pause" { 1 } else { 2 }, SeqCst);
            return Ok(());
        }
        if !stage.is_empty() {
            return Err("Model setup is already running.".into());
        }
        CONTROL.store(0, SeqCst);
        BYTES.store(0, SeqCst);
        *stage = "Preparing";
    }
    tauri::async_runtime::spawn_blocking(move || {
        let _reset = Reset;
        let base = directory(&super::data(&app)?.join("models"))?;
        let partial = base.join(format!("{}.partial", m.revision));
        if action == "install" {
            if let Err(e) = install(&base) {
                if CONTROL.load(SeqCst) == 2 && partial.exists() {
                    fs::remove_dir_all(partial).map_err(storage)?
                }
                return Err(e);
            }
        } else if action == "cancel" {
            if partial.exists() {
                fs::remove_dir_all(partial).map_err(storage)?
            }
            return Ok(());
        } else if action != "activate" && action != "remove" {
            return Err("Unknown model action.".into());
        }
        let _batch = super::BATCH
            .try_lock()
            .map_err(|_| "Finish analysis before changing models.")?;
        if action == "remove" {
            shutdown();
            let path = base.join(m.revision);
            if path.exists() {
                fs::remove_dir_all(path).map_err(storage)?
            }
            let _ = fs::remove_file(base.join("active"));
            return Ok(());
        }
        *STAGE.lock().unwrap() = "Starting model";
        activate(&app, &base).map(|_| ())
    })
    .await
    .map_err(super::message)?
}
