#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod local_models;
use serde_json::Value;
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::Mutex,
};
use tauri::{AppHandle, Emitter, Manager};

static BATCH: Mutex<()> = Mutex::new(());
static JOB: Mutex<()> = Mutex::new(());
fn message(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn data(app: &AppHandle) -> Result<PathBuf, String> {
    let root = app.path().app_local_data_dir().map_err(message)?;
    fs::create_dir_all(&root).map_err(message)?;
    Ok(root)
}
#[tauri::command]
fn stop(app: AppHandle) -> Result<(), String> {
    fs::write(data(&app)?.join("stop"), b"stop").map_err(message)
}

#[tauri::command]
fn list_local_models(app: AppHandle) -> Result<Value, String> {
    local_models::list(&app)
}

#[cfg(debug_assertions)]
fn worker(_app: &AppHandle) -> Result<Command, String> {
    let desktop = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let python = desktop.join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    });
    let mut cmd = Command::new(python);
    cmd.arg(desktop.join("../desktop_worker.py"));
    Ok(cmd)
}
#[cfg(not(debug_assertions))]
fn worker(app: &AppHandle) -> Result<Command, String> {
    Ok(Command::new(
        app.path()
            .resource_dir()
            .map_err(message)?
            .join("engine")
            .join(if cfg!(windows) {
                "worker.exe"
            } else {
                "worker"
            }),
    ))
}

#[tauri::command]
async fn execute(app: AppHandle, mut job: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = JOB.lock().map_err(message)?;
        let root = data(&app)?;
        let _batch = if job["action"] == "analyse" {
            Some(BATCH.try_lock().map_err(|_| "Wait for model setup.")?)
        } else {
            None
        };
        local_models::prepare(&app, &mut job)?;
        let stop_file = root.join("stop");
        if stop_file.exists() {
            fs::remove_file(stop_file).map_err(message)?;
        }
        let mut cmd = worker(&app)?;
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd
            .arg(root)
            .env("PYTHONUTF8", "1")
            .env("PYTHON_DOTENV_DISABLED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Cannot start the video engine. {e}"))?;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(job.to_string().as_bytes())
            .map_err(message)?;
        let mut output = Err("Video engine stopped. Check History before retrying.".to_string());
        for line in BufReader::new(child.stdout.take().unwrap())
            .lines()
            .map_while(Result::ok)
        {
            if let Ok(obj) = serde_json::from_str::<Value>(&line) {
                if let Some(progress) = obj.get("progress") {
                    let _ = app.emit("progress", progress);
                }
                if let Some(result) = obj.get("result") {
                    output = Ok(result.clone());
                }
                if let Some(error) = obj["error"].as_str() {
                    output = Err(error.to_string());
                }
            }
        }
        child.wait().map_err(message)?;
        output
    })
    .await
    .map_err(message)?
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            execute,
            stop,
            list_local_models,
            local_models::manage_model
        ])
        .build(tauri::generate_context!())
        .expect("Cannot open Smart Video Rename")
        .run(|_, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                local_models::shutdown()
            }
        });
}
