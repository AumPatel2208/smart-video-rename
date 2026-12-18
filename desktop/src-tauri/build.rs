fn main() {
    // Development uses desktop/.venv directly. The release bundle includes
    // the matching platform's PyInstaller output as a Tauri resource.
    if std::env::var("PROFILE").as_deref() == Ok("debug") {
        std::fs::create_dir_all("binaries/worker").expect("Cannot prepare resource directory");
    }
    tauri_build::build()
}
