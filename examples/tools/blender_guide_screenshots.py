"""blender_guide_screenshots.py — 自动截取 Blender 5.1 界面截图（GUI 模式运行）。

用法：
  blender <file.blend> --window-geometry 40 40 1600 900 -P blender_guide_screenshots.py -- <out_dir>

说明：
  - 通过 bpy.app.timers 在窗口就绪后按步骤配置界面并调用
    bpy.ops.screen.screenshot(filepath=...) 保存整窗截图；
  - 只截取 Blender 自身窗口内容，不依赖系统截屏；
  - 用于生成《Blender 5.1 面向 Maya 用户操作手册》的配图。
"""
import math
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = (argv[0] if argv else "screenshots").replace("\\", "/")

STATE = {"i": 0, "shots": []}
STEPS = []


def shot(name):
    path = f"{OUT}/{name}.png"
    try:
        bpy.ops.screen.screenshot(filepath=path)
        STATE["shots"].append({"name": name, "path": path, "ok": True})
        print("SHOT_OK", name, path)
    except Exception as exc:  # noqa: BLE001
        STATE["shots"].append({"name": name, "path": path, "ok": False, "err": repr(exc)})
        print("SHOT_FAIL", name, repr(exc))


def view3ds():
    return [a for a in bpy.context.screen.areas if a.type == "VIEW_3D"]


def set_shading(mode, wire_overlay=False, stats=False, cam=False):
    for area in view3ds():
        sp = area.spaces.active
        sp.shading.type = mode
        sp.overlay.show_wireframes = wire_overlay
        sp.overlay.show_stats = stats
        sp.region_3d.view_perspective = "CAMERA" if cam else "PERSP"


def first_mesh():
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.materials:
            return o
    for o in bpy.data.objects:
        if o.type == "MESH":
            return o
    return None


def set_props_context(ctx):
    for area in bpy.context.screen.areas:
        if area.type == "PROPERTIES":
            area.spaces.active.context = ctx
            return area
    return None


def bottom_area():
    areas = sorted(bpy.context.screen.areas, key=lambda a: a.y)
    return areas[0] if areas else None


def make_animation():
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 1))
    obj = bpy.context.object
    obj.name = "GuideCube"
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 30
    for f, loc in ((1, (0, 0, 1)), (15, (1, 0, 1.5)), (30, (2, 0, 1))):
        scene.frame_set(f)
        obj.location = loc
        obj.keyframe_insert("location", frame=f)
    scene.frame_set(10)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return obj


def make_armature_edit():
    bpy.ops.object.armature_add(enter_editmode=True, location=(-2, 0, 0))
    arm = bpy.context.object
    arm.name = "GuideArmature"
    eb = arm.data.edit_bones
    root = eb[0]
    root.name = "root"
    root.head = (0, 0, 0)
    root.tail = (0, 0, 0.4)
    spine = eb.new("spine")
    spine.head = (0, 0, 0.4)
    spine.tail = (0, 0.0, 0.9)
    spine.parent = root
    spine.use_connect = True
    arm.data.show_axes = True
    bpy.ops.object.mode_set(mode="EDIT")
    return arm


def make_weight_paint():
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(2, 0, 0))
    mesh = bpy.context.object
    mesh.name = "GuideMesh"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=8)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.armature_add(location=(2, 0, 0.3))
    arm = bpy.context.object
    arm.name = "GuideSkinArmature"
    bpy.context.view_layer.objects.active = mesh
    mesh.select_set(True)
    arm.select_set(True)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    return mesh


def step():
    i = STATE["i"]
    if i >= len(STEPS):
        print("SHOTS_JSON " + str(len(STATE["shots"])))
        bpy.ops.wm.quit_blender()
        return None
    name, fn = STEPS[i]
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        print("SETUP_FAIL", name, repr(exc))
    bpy.app.timers.register(lambda: (shot(name), advance()), first_interval=1.5)
    return None


def advance():
    STATE["i"] += 1
    bpy.app.timers.register(step, first_interval=0.8)
    return None


# ------------------------------- 步骤定义 -------------------------------
def s_layout():
    set_shading("SOLID", wire_overlay=False, stats=False, cam=False)


def s_wire():
    set_shading("WIREFRAME")


def s_solid_wire():
    set_shading("SOLID", wire_overlay=True, stats=True)


def s_material():
    set_shading("MATERIAL")


def s_rendered():
    set_shading("RENDERED")


def s_camera():
    set_shading("SOLID", stats=True, cam=True)


def s_transform():
    set_shading("SOLID", stats=True, cam=False)
    obj = first_mesh()
    if obj:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    set_props_context("OBJECT")
    bpy.ops.object.mode_set(mode="OBJECT")


def s_material_nodes():
    obj = first_mesh()
    if obj:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if obj.data.materials:
            mat = obj.data.materials[0]
            area = bottom_area()
            if area:
                area.type = "NODE_EDITOR"
                area.ui_type = "ShaderNodeTree"
                sp = area.spaces.active
                sp.shader_type = "OBJECT"
                try:
                    sp.node_tree = mat.node_tree
                    sp.pin = True
                except Exception:  # noqa: BLE001
                    pass
    set_props_context("MATERIAL")


def s_camera_props():
    cam = bpy.context.scene.camera
    if cam:
        bpy.ops.object.select_all(action="DESELECT")
        cam.select_set(True)
        bpy.context.view_layer.objects.active = cam
    set_props_context("DATA")


def s_dopesheet():
    make_animation()
    area = bottom_area()
    if area:
        area.type = "DOPE_SHEET"


def s_graph():
    area = bottom_area()
    if area:
        area.type = "GRAPH_EDITOR"


def s_armature():
    make_armature_edit()


def s_weight_paint():
    make_weight_paint()


STEPS = [
    ("01_layout", s_layout),
    ("02_wireframe", s_wire),
    ("03_solid_wire_overlay", s_solid_wire),
    ("04_material_preview", s_material),
    ("05_rendered", s_rendered),
    ("06_camera_view", s_camera),
    ("07_object_transform", s_transform),
    ("08_material_nodes", s_material_nodes),
    ("09_camera_props", s_camera_props),
    ("10_dopesheet", s_dopesheet),
    ("11_graph_editor", s_graph),
    ("12_armature_edit", s_armature),
    ("13_weight_paint", s_weight_paint),
]

bpy.app.timers.register(step, first_interval=3.0)
