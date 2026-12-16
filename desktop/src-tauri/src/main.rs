#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    net::TcpStream,
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Manager, RunEvent, State, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_dialog::DialogExt;

const HIDE_CONSOLE: u32 = 0x08000000;

#[derive(Clone, Deserialize, Serialize)]
struct Connection {
    url: String,
    token: String,
    pid: u32,
    version: u32,
    generation: Option<String>,
}

struct Backend {
    child: Child,
    connection: Connection,
}

struct Engine {
    root: PathBuf,
    process: Mutex<Option<Backend>>,
}

fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Engine {
    fn connection(&self, app: &AppHandle) -> Result<Connection, String> {
        let mut process = self.process.lock().map_err(error)?;
        if let Some(backend) = process.as_mut() {
            if backend.child.try_wait().map_err(error)?.is_none() {
                return Ok(backend.connection.clone());
            }
        }
        let discovery = self.root.join("connection.json");
        let resource = app.path().resource_dir().map_err(error)?.join("engine");
        let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let engine = std::env::var_os("MOTION_BRIDGE_ENGINE").map(PathBuf::from)
            .unwrap_or_else(|| if resource.join("product/service.py").is_file() { resource } else { dev });
        let configured = fs::read_to_string(self.root.join("python-path.txt")).ok();
        let python = std::env::var_os("MOTION_BRIDGE_PYTHON").map(PathBuf::from)
            .or_else(|| configured.map(|value| PathBuf::from(value.trim_start_matches('\u{feff}').trim())))
            .unwrap_or_else(|| engine.join("python/python.exe"));
        if !python.is_file() {
            return Err(format!("请设置 MOTION_BRIDGE_PYTHON 或在 {} 中填写 Python 3.10 / FBX SDK 解释器路径",
                               self.root.join("python-path.txt").display()));
        }
        let log = fs::File::create(self.root.join("engine.log")).map_err(error)?;
        let generation = format!("{}-{}", std::process::id(),
                                 SystemTime::now().duration_since(UNIX_EPOCH).map_err(error)?.as_nanos());
        let mut child = Command::new(python)
            .args(["-s", "-E", "-B", "-m", "product.service", "serve", "--project"])
            .arg(self.root.join("projects")).arg("--discovery").arg(&discovery)
            .arg("--generation").arg(&generation)
            .current_dir(&engine).stdin(Stdio::null())
            .stdout(log.try_clone().map_err(error)?).stderr(log)
            .creation_flags(HIDE_CONSOLE).spawn().map_err(error)?;
        let deadline = Instant::now() + Duration::from_secs(12);
        while Instant::now() < deadline {
            if let Ok(raw) = fs::read(&discovery) {
                if let Ok(info) = serde_json::from_slice::<Connection>(&raw) {
                    if info.generation.as_deref() == Some(generation.as_str()) {
                        *process = Some(Backend { child, connection: info.clone() });
                        return Ok(info);
                    }
                }
            }
            if child.try_wait().map_err(error)?.is_some() { break; }
            thread::sleep(Duration::from_millis(100));
        }
        let _ = child.kill();
        let _ = child.wait();
        Err(format!("Python 服务启动失败。日志 {}", self.root.join("engine.log").display()))
    }

    fn stop(&self) {
        let Ok(mut process) = self.process.lock() else { return };
        let Some(mut backend) = process.take() else { return };
        if let Some(address) = backend.connection.url.strip_prefix("http://") {
            if let Ok(socket) = address.parse() {
                if let Ok(mut request) = TcpStream::connect_timeout(&socket, Duration::from_millis(400)) {
                    let _ = request.set_write_timeout(Some(Duration::from_millis(400)));
                    let _ = write!(request,
                        "POST /shutdown HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        backend.connection.token);
                }
            }
        }
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) {
            if matches!(backend.child.try_wait(), Ok(Some(_))) { return; }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = backend.child.kill();
        let _ = backend.child.wait();
    }
}

#[tauri::command]
async fn connection(app: AppHandle, state: State<'_, Engine>) -> Result<Connection, String> {
    state.connection(&app)
}

#[tauri::command]
async fn pick_source(app: AppHandle) -> Result<Option<String>, String> {
    app.dialog().file().add_filter("Motion", &["fbx", "glb", "gltf", "bvh"]).blocking_pick_file()
        .map(|f| f.into_path().map(|p| p.to_string_lossy().into_owned()).map_err(error)).transpose()
}

fn result_path(state: &Engine, job: &str) -> Result<PathBuf, String> {
    if job.len() != 32 || !job.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return Err("任务 ID 无效".into());
    }
    let path = state.root.join("projects").join(job).join("result");
    if !path.is_dir() { return Err("任务产物不存在".into()); }
    Ok(path)
}

#[tauri::command]
async fn export_fbx(app: AppHandle, state: State<'_, Engine>, job: String, unit: String) -> Result<bool, String> {
    let filename = match unit.as_str() {
        "m" | "cm" => format!("motion.{unit}.fbx"),
        "reference_m" => "base_human_skeleton_tpose.fbx".to_string(),
        "reference_cm" => "base_human_skeleton_tpose_maya_cm.fbx".to_string(),
        "target" => "target.fbx".to_string(),
        "target_all" => "target.all-takes.fbx".to_string(),
        "repaired" => "repaired.fbx".to_string(),
        _ => return Err("未知 FBX 产物".into())
    };
    let folder = result_path(&state, &job)?;
    let mut source = folder.join(&filename);
    if !source.is_file() {
        match unit.as_str() {
            "reference_m" => source = folder.join("unified_biped_reference.fbx"),
            "reference_cm" => source = folder.join("unified_biped_reference_maya_cm.fbx"),
            _ => {}
        }
    }
    let Some(output) = app.dialog().file().set_file_name(&filename).add_filter("FBX", &["fbx"]).blocking_save_file()
        else { return Ok(false) };
    let output = output.into_path().map_err(error)?;
    if Path::extension(&output).and_then(|s| s.to_str()).map(str::to_ascii_lowercase).as_deref() != Some("fbx") {
        return Err("请选择 .fbx 输出文件".into());
    }
    fs::copy(source, output).map_err(error)?;
    Ok(true)
}

#[tauri::command]
fn open_job_folder(state: State<'_, Engine>, job: String) -> Result<(), String> {
    Command::new("explorer.exe").arg(result_path(&state, &job)?).spawn().map_err(error)?;
    Ok(())
}

fn focus(app: &AppHandle, label: &str) -> Result<bool, String> {
    if let Some(window) = app.get_webview_window(label) {
        window.unminimize().map_err(error)?;
        window.show().map_err(error)?;
        window.set_focus().map_err(error)?;
        return Ok(true);
    }
    Ok(false)
}

#[tauri::command]
async fn show_window(app: AppHandle, kind: String) -> Result<(), String> {
    let title = match kind.as_str() {
        "mapping" => "Motion Bridge · 骨架映射",
        "pose" => "Motion Bridge · 姿势修正",
        _ => return Err("窗口类型无效".into()),
    };
    if !focus(&app, &kind)? {
        WebviewWindowBuilder::new(&app, &kind, WebviewUrl::App(format!("index.html?window={kind}").into()))
            .title(title).inner_size(1180., 770.).min_inner_size(820., 540.).build().map_err(error)?;
    }
    Ok(())
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| { let _ = focus(app, "main"); }))
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let root = std::env::var_os("MOTION_BRIDGE_APPDATA").map(PathBuf::from)
                .unwrap_or(app.path().local_data_dir()?.join("Motion Bridge"));
            fs::create_dir_all(&root)?;
            app.manage(Engine { root, process: Mutex::new(None) });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![connection, pick_source, show_window, export_fbx, open_job_folder])
        .build(tauri::generate_context!()).expect("Motion Bridge Tauri setup");
    app.run(|app, event| {
        if matches!(event, RunEvent::Exit) { app.state::<Engine>().stop(); }
    });
}
