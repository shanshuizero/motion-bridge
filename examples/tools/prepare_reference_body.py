"""prepare_reference_body.py — 从资产包中提取一个完整身体并归一化为 1.70m 工作文件。

用法：
  blender -b human_base_meshes_bundle.blend -P prepare_reference_body.py -- <out.blend> [object_name]

行为（只影响新文件，不修改原资产包）：
  1. 只保留指定身体对象，删除其余对象；
  2. 统一缩放到身高 1.700 m；
  3. 平移使脚底 Z=0、左右居中、原点在世界原点；
  4. 应用全部变换；
  5. 场景设为米制、30fps；
  6. 另存为 <out.blend>，并输出一份 JSON 摘要到 stdout。
"""
import bpy
import json
import os
import sys
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_path = argv[0] if argv else bpy.path.abspath("//reference_body_170.blend")
obj_name = argv[1] if len(argv) > 1 else "GEO-body_male_realistic"
TARGET_HEIGHT = 1.70


def world_bbox(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def main():
    obj = bpy.data.objects.get(obj_name)
    if obj is None or obj.type != "MESH":
        raise RuntimeError(f"找不到网格对象: {obj_name}")

    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # 删除其余对象（只在新文件里；原 .blend 不保存）
    for o in list(bpy.data.objects):
        if o is not obj:
            bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)

    obj.parent = None
    obj.matrix_parent_inverse.identity()
    # 把当前世界矩阵烘焙进网格数据（后台模式下 bpy.ops.transform_apply 会静默取消，不用 ops）
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()

    def vert_bbox():
        mn = Vector((1e18, 1e18, 1e18))
        mx = Vector((-1e18, -1e18, -1e18))
        for v in obj.data.vertices:
            for i in range(3):
                mn[i] = min(mn[i], v.co[i])
                mx[i] = max(mx[i], v.co[i])
        return mn, mx

    # 1) 统一缩放到目标身高
    mn, mx = vert_bbox()
    height = mx.z - mn.z
    factor = TARGET_HEIGHT / height if height > 0 else 1.0
    obj.data.transform(Matrix.Scale(factor, 4))
    obj.data.update()

    # 2) 平移：脚底 Z=0，X/Y 居中
    mn, mx = vert_bbox()
    offset = Vector(((mn.x + mx.x) / 2.0, (mn.y + mx.y) / 2.0, mn.z))
    obj.data.transform(Matrix.Translation(-offset))
    obj.data.update()

    # 3) 确认对象矩阵为单位阵（原点落在世界原点，scale=1）
    obj.matrix_world = Matrix.Identity(4)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # 4) 场景设置
    scene = bpy.context.scene
    scene.name = "ReferenceBody"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 1

    # 5) 命名与集合
    obj.name = "BodyMale_170"
    obj.data.name = "BodyMale_170_mesh"
    coll = bpy.data.collections.new("Reference")
    scene.collection.children.link(coll)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)

    # 6) 保存
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)

    mn, mx = world_bbox(obj)
    summary = {
        "source_object": obj_name,
        "saved": out_path,
        "object": obj.name,
        "vertices": len(obj.data.vertices),
        "polygons": len(obj.data.polygons),
        "dimensions": [round(v, 4) for v in obj.dimensions],
        "bbox_min": [round(v, 4) for v in mn],
        "bbox_max": [round(v, 4) for v in mx],
        "height_m": round(mx.z - mn.z, 4),
        "feet_z": round(mn.z, 4),
        "scale_applied": [round(v, 6) for v in obj.scale],
        "modifiers": [m.type for m in obj.modifiers],
        "unit_system": scene.unit_settings.system,
        "fps": scene.render.fps,
        "notes": [
            "原点在世界原点，脚底 Z=0，身高 1.700 m",
            "人体朝向需在视口确认：前视图应看到正脸（面朝 -Y）",
            "Multires 修改器保留，绑定前可降低 viewport levels",
        ],
    }
    print("PREPARE_REPORT " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
