import { invoke, isTauri } from "@tauri-apps/api/core";

type Connection = { url: string; token: string };

let connection: Promise<Connection> | undefined;
function connect() {
  connection ??= (isTauri()
    ? invoke<Connection>("connection")
    : fetch("/__motion_bridge").then(async (response) => {
      if (!response.ok) throw new Error("请启动 Motion Bridge 本地服务");
      return response.json() as Promise<Connection>;
    })).catch(error => { connection = undefined; throw error; });
  return connection;
}

export async function request(path: string, body?: object) {
  const { url, token } = await connect();
  const response = await fetch(url + path, {
    method: body === undefined ? "GET" : "POST",
    headers: { Authorization: "Bearer " + token, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).catch(error => { connection = undefined; throw error; });
  if (response.status === 401) connection = undefined;
  if (!response.ok) {
    const value = await response.json().catch(() => ({}));
    throw new Error(value.error || "本地服务请求失败");
  }
  return response;
}

export async function json<T>(path: string, body?: object): Promise<T> {
  return (await request(path, body)).json();
}

export async function file<T>(job: string, name: string): Promise<T> {
  return json("/jobs/" + job + "/files/" + name);
}

export async function track(job: string, name: string): Promise<Float32Array> {
  return new Float32Array(await (await request("/jobs/" + job + "/files/" + name)).arrayBuffer());
}

export function pickSource() {
  return isTauri() ? invoke<string | null>("pick_source") : Promise.resolve(null);
}

export function showWindow(kind: string) {
  return isTauri() ? invoke("show_window", { kind }) : Promise.resolve();
}

export async function exportFile(job: string, unit: string) {
  if (isTauri()) return invoke<boolean>("export_fbx", { job, unit });
  const filename = ({target:"target.fbx",target_all:"target.all-takes.fbx",repaired:"repaired.fbx",reference_m:"base_human_skeleton_tpose.fbx",
    reference_cm:"base_human_skeleton_tpose_maya_cm.fbx"} as Record<string,string>)[unit] || "motion."+unit+".fbx";
  const response = await request("/jobs/" + job + "/files/"+filename);
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return true;
}

export function openJobFolder(job: string) {
  return isTauri() ? invoke("open_job_folder", { job }) : Promise.resolve();
}
