"""blender_guide_shots_clean.py — 干净演示场景截图（GUI 模式，基于空 .blend 启动）。

用法：
  blender <empty.blend> --window-geometry 20 20 1600 900 -P blender_guide_shots_clean.py -- <out_dir>
"""
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = (argv[0] if argv else "shots").replace("\\", "/")
STATE = {"i": 0}


def area_of(kind):
    for a in bpy.context.screen.areas:
        if a.type == kind:
            return a
    return None


def v3d():
    return area_of("VIEW_3D")


def big_area():
    for kind in ("VIEW_3D", "NODE_EDITOR", "DOPESHEET_EDITOR", "GRAPH_EDITOR"):
        a = area_of(kind)
        if a:
            return a
    return None


def set_big_type(kind, ui=None):
    area = big_area()
    if area:
        area.type = kind
        if ui:
            try:
                area.ui_type = ui
            except Exception:  # noqa: BLE001
                pass
    return area


def override(area):
    region = next((r for r in area.regions if r.type == "WINDOW"), None) if area else None
    return bpy.context.temp_override(window=bpy.context.window, area=area, region=region)


def frame_all():
    area = v3d()
    if area:
        try:
            with override(area):
                bpy.ops.view3d.view_all()
        except Exception as exc:  # noqa: BLE001
            print("FRAME_FAIL", repr(exc))


def frame_selected():
    area = v3d()
    if area:
        try:
            with override(area):
                bpy.ops.view3d.view_selected()
        except Exception as exc:  # noqa: BLE001
            print("FRAME_SEL_FAIL", repr(exc))


def editor_view_all_any(op):
    area = big_area()
    if area:
        try:
            with override(area):
                op()
        except Exception as exc:  # noqa: BLE001
            print("EDITOR_VIEW_FAIL", repr(exc))


def set_shading(mode, wire=False, stats=False, cam=False):
    area = v3d()
    if not area:
        return
    sp = area.spaces.active
    sp.shading.type = mode
    sp.overlay.show_wireframes = wire
    sp.overlay.show_stats = stats
    sp.region_3d.view_perspective = "CAMERA" if cam else "PERSP"


def props_ctx(ctx):
    area = area_of("PROPERTIES")
    if area:
        try:
            area.spaces.active.context = ctx
        except Exception:  # noqa: BLE001
            pass


def select_only(obj):
    if obj is None:
        return
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def select_cube_monkey():
    bpy.ops.object.select_all(action="DESELECT")
    for n in ("DemoCube", "Suzanne"):
        o = bpy.data.objects.get(n)
        if o:
            o.select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects.get("DemoCube")


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


def setup_lighting_camera():
    scene = bpy.context.scene
    bpy.ops.object.light_add(type="AREA", location=(3, -3, 5))
    light = bpy.context.object
    light.data.energy = 800
    bpy.ops.object.camera_add(location=(4.2, -5.0, 3.2))
    cam = bpy.context.object
    cam.name = "DemoCamera"
    target = Vector((0, 0, 0.6))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam


def base_scene():
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    cube = bpy.context.object
    cube.name = "DemoCube"
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_monkey_add(location=(1.7, 0, 0.7), size=1.0)
    bpy.ops.object.shade_smooth()
    setup_lighting_camera()
    frame_all()
    props_ctx("OBJECT")


def add_material():
    cube = bpy.data.objects.get("DemoCube")
    mat = bpy.data.materials.new("DemoMaterial")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.8, 0.25, 0.1, 1)
        bsdf.inputs["Metallic"].default_value = 0.3
        bsdf.inputs["Roughness"].default_value = 0.35
    cube.data.materials.append(mat)
    return mat


def select_cube():
    cube = bpy.data.objects.get("DemoCube")
    select_only(cube)
    return cube


def add_modifier():
    cube = select_cube()
    if cube:
        m = cube.modifiers.new("Subdivision", "SUBSURF")
        m.levels = 2
        m.render_levels = 2
    props_ctx("MODIFIER")


def animate_cube():
    cube = select_cube()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 40
    for f, loc, rot in ((1, (-1.0, 0, 0.5), (0, 0, 0)),
                        (20, (0.0, 0, 1.2), (0, 0, 0.8)),
                        (40, (1.4, 0, 0.5), (0, 0, 1.6))):
        scene.frame_set(f)
        cube.location = loc
        cube.rotation_euler = rot
        cube.keyframe_insert("location", frame=f)
        cube.keyframe_insert("rotation_euler", frame=f)
    scene.frame_set(20)
    props_ctx("OBJECT")


def make_armature():
    set_big_type("VIEW_3D")
    clear_scene()
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
    arm = bpy.context.object
    arm.name = "DemoArmature"
    arm.data.display_type = "OCTAHEDRAL"
    arm.data.show_axes = True
    eb = arm.data.edit_bones
    root = eb[0]
    root.name = "root"
    root.head = (0, 0, 0)
    root.tail = (0, 0, 0.45)
    spine = eb.new("spine")
    spine.head = (0, 0, 0.45)
    spine.tail = (0, 0, 0.95)
    spine.parent = root
    spine.use_connect = True
    arm_b = eb.new("arm_L")
    arm_b.head = (0, 0, 0.9)
    arm_b.tail = (0.5, 0, 0.95)
    arm_b.parent = spine
    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.object.mode_set(mode="EDIT")
    frame_selected()
    props_ctx("DATA")


def make_weight_paint():
    set_big_type("VIEW_3D")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=1.6)
    mesh = bpy.context.object
    mesh.name = "DemoSkinMesh"
    bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
    arm = bpy.context.object
    arm.name = "DemoSkinArmature"
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    b0 = eb[0]
    b0.name = "root"
    b0.head = (0, 0, 0)
    b0.tail = (0, 0, 0.6)
    b1 = eb.new("spine")
    b1.head = (0, 0, 0.6)
    b1.tail = (0, 0, 1.2)
    b1.parent = b0
    b1.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    select_only(mesh)
    bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
    frame_selected()


def shot(name):
    path = f"{OUT}/{name}.png"
    try:
        bpy.ops.screen.screenshot(filepath=path)
        print("SHOT_OK", path)
    except Exception as exc:  # noqa: BLE001
        print("SHOT_FAIL", name, repr(exc))


def s_material_nodes():
    mat = add_material()
    set_big_type("NODE_EDITOR", "ShaderNodeTree")
    area = big_area()
    if area:
        sp = area.spaces.active
        try:
            sp.shader_type = "OBJECT"
            sp.pin = True
            sp.node_tree = mat.node_tree
        except Exception as exc:  # noqa: BLE001
            print("NODE_SET_FAIL", repr(exc))
    select_cube_monkey()
    editor_view_all_any(bpy.ops.node.view_all)


def s_anim_dope():
    animate_cube()
    set_big_type("DOPESHEET_EDITOR")
    editor_view_all_any(bpy.ops.action.view_all)


def s_anim_graph():
    set_big_type("GRAPH_EDITOR")
    editor_view_all_any(bpy.ops.graph.view_all)


SEQ = [
    ("01_solid", lambda: (select_cube_monkey(), set_shading("SOLID"), frame_selected())),
    ("02_wireframe", lambda: (select_cube_monkey(), set_shading("WIREFRAME"), frame_selected())),
    ("03_solid_wire_overlay", lambda: (select_cube_monkey(), set_shading("SOLID", wire=True, stats=True), frame_selected())),
    ("04_material_preview", lambda: (select_cube_monkey(), set_shading("MATERIAL"), frame_selected())),
    ("05_rendered", lambda: (select_cube_monkey(), set_shading("RENDERED"), frame_selected())),
    ("06_camera_view", lambda: (select_only(bpy.context.scene.camera), set_shading("SOLID", stats=True, cam=True), props_ctx("DATA"))),
    ("07_object_transform", lambda: (select_cube(), set_shading("SOLID"), props_ctx("OBJECT"), frame_selected())),
    ("08_modifiers", lambda: add_modifier()),
    ("09_material_nodes", lambda: s_material_nodes()),
    ("10_dopesheet", lambda: s_anim_dope()),
    ("11_graph_editor", lambda: s_anim_graph()),
    ("12_armature_edit", lambda: make_armature()),
    ("13_weight_paint", lambda: make_weight_paint()),
]


def run_step():
    i = STATE["i"]
    if i >= len(SEQ):
        bpy.ops.wm.quit_blender()
        return None
    name, fn = SEQ[i]
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        print("SETUP_FAIL", name, repr(exc))
    bpy.app.timers.register(lambda: (shot(name), advance()), first_interval=1.2)
    return None


def advance():
    STATE["i"] += 1
    bpy.app.timers.register(run_step, first_interval=0.6)
    return None


def boot():
    try:
        base_scene()
    except Exception as exc:  # noqa: BLE001
        print("BOOT_FAIL", repr(exc))
    bpy.app.timers.register(run_step, first_interval=1.0)
    return None


bpy.app.timers.register(boot, first_interval=2.0)
