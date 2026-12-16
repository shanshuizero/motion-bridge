# 16 · Blender 改 Maya 键位/视图操作（Maya 用户迁移指南）

> 依据：Blender 5.1 自带键位预设 `Industry_Compatible.py` 与 `industry_compatible_data.py`（`scripts/presets/keyconfig/`），下表绑定均已在该文件里核对。
> 目标：视图、选择、变换、最大化尽量接近 Maya，同时不破坏 Blender 常用功能。

---

## 16.1 最快方案：切换到 Industry Compatible 预设

1. `Edit > Preferences > Keymap`
2. 顶部 **Keymap Preset** 下拉 → 选 **`Industry Compatible`**
3. 点右上角 `Save Preferences`（或关闭窗口时自动保存）

切换后与 Maya 的对应关系（已核对）：

| 操作 | Maya 习惯 | Industry Compatible 实际绑定 |
|---|---|---|
| 旋转视图（Tumble） | Alt + 左键 | ✅ `Alt + 左键` |
| 平移视图（Track） | Alt + 中键 | ✅ `Alt + 中键` |
| 缩放视图（Dolly） | Alt + 右键 | ✅ `Alt + 右键` |
| 框选选中物体（Frame Selected） | F | ✅ `F` |
| 显示全部（Frame All） | A | ✅ `A` |
| 选择工具 | Q | ✅ `Q`（Select Box） |
| 移动 / 旋转 / 缩放 | W / E / R | ✅ `W / E / R` |
| 点选 / 框选 | 左键 / 拖拽 | ✅ 左键点选、Q 工具拖拽框选 |
| 加选 | Shift + 左键 | ⚠️ Blender 是 Shift=切换（再点取消） |
| 全选 / 取消选择 | — | `Ctrl+A` / `Alt+A` |
| 播放动画 | 视配置 | `Space`（注意与最大化冲突） |

> 结论：**视图导航、F/A、Q/W/E/R 这几项切到 Industry Compatible 后就已经和 Maya 基本一致。**

---

## 16.2 需要手工补的 3 项

### ① 最大化当前视图（Maya 的“Space 最大化”）

Blender 的“最大化区域”命令默认是 **`Ctrl+Space`**、全屏是 `Ctrl+Alt+Space`；但 **Industry Compatible 预设没有绑定 `Ctrl+Space`**，需要手工加：

1. `Edit > Preferences > Keymap`
2. 搜索框输入 **`Maximize Area`**（必要时搜 `screen_full_area`）
3. 展开对应项 → 点右侧按键区域 → 按下 **`Ctrl+Space`**；若列表里没有该项，用 `Add New` 新建并选 `3D View`/`Window`
4. 想用 **`Space`** 最大化：先把播放键改掉（`Timeline` 的 Play 目前是 `Space`），再把 `Maximize Area` 绑到 `Space`

### ② 右键菜单 / 标记菜单

- Blender 右键 = **上下文菜单**（不是 Maya 的 marking menu），Industry Compatible 保留这一行为；
- Blender 官方**没有** Maya 标记菜单；想要更接近需装社区 addon（如 Maya-style marking menus、Pie Menu 类插件），非官方、需自行评估兼容性；
- 折中：右键菜单 + `Q/W/E/R` 工具已能覆盖大部分操作。

### ③ 选择语义（可选）

- Maya：`Shift` 加选、`Ctrl` 减选；
- Blender Industry：`Shift` = 切换（toggle，已选再点会取消）、`Ctrl` = 中心点选择。
- 要完全一致需在 Keymap 里逐项改 `view3d.select` 的 `toggle/extend` 参数，**不建议大改**，容易与其它模式冲突。

---

## 16.3 让视图手感更像 Maya 的偏好设置

| 设置 | 位置 | 建议 |
|---|---|---|
| 缩放到鼠标位置 | `Preferences > Navigation > Zoom to Mouse Position` | 勾选（Maya 手感） |
| 旋转方式 | `Preferences > Navigation > Orbit Method` | `Turntable`（默认，接近 Maya） |
| 没有中键鼠标 | `Preferences > Input > Emulate 3 Button Mouse` | 勾选 |
| 视图裁剪 | `N` 面板 → `View` → `Clip Start / End` | `0.1 / 1000`（避免近处模型被裁掉） |
| 四视图 | `Ctrl+Alt+Q` | Blender 默认 |

> 之前“模型看不见”就是 `Clip Start = 1 m` 导致的，与键位无关。

---

## 16.4 团队共享键位

- `Preferences > Keymap` 右上角 **`Export`** 可把当前键位导出为 `.py`，团队 `Import` 即可统一；
- 建议：统一用 `Industry Compatible`，再把 16.2 的 `Maximize Area` 等少量补充键写进团队说明。

---

## 16.5 回退

- `Keymap Preset` 切回 **`Blender`** 即恢复默认；
- 自定义按键可在 `Keymap` 列表里删除；
- 注意：切换预设会改变很多细节（选择、视图、工具），建议先在空场景试一遍再用于生产。
