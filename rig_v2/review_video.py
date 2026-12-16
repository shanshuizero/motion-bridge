"""Render a synced X-ray joint review with the SDK-imported V2 meshes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fbxpipe.core import FbxFile, fbx_matrix_np
from .cli import write_json
from .transfer import rig_record

SIZE = (1280,720)
SOURCE_COLOR = (1.,.25,.31)
V2_COLOR = (.22,.59,1.)
VERTEX = """
#version 330
in vec3 vertex;
uniform mat4 view;
uniform float dot_size;
out vec3 point;
void main() {
    point = vertex;
    gl_Position = view*vec4(vertex,1.);
    gl_PointSize = dot_size;
}
"""
FRAGMENT = """
#version 330
in vec3 point;
out vec4 frag;
uniform vec3 color;
uniform int draw_mode;
void main() {
    if(draw_mode==2 && distance(gl_PointCoord,vec2(.5))>.48) discard;
    float light = 1.;
    if(draw_mode==1) {
        vec3 n = normalize(cross(dFdx(point),dFdy(point)));
        light = .52 + .38*abs(dot(n,normalize(vec3(.35,.8,.5))));
    }
    frag = vec4(color*light,1.);
}
"""
HUD_VERT = """
#version 330
out vec2 uv;
void main() {
    uv = vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position = vec4(uv*2.-1.,0.,1.);
}
"""
HUD_FRAG = """
#version 330
in vec2 uv;
out vec4 frag;
uniform sampler2D label;
uniform float progress;
void main() {
    frag = texture(label,vec2(uv.x,1.-uv.y));
    if(uv.y>.043 && uv.y<.047 && uv.x<progress) frag=vec4(.32,.65,1.,1.);
}
"""


def geometry(path, names):
    vertices, parents, triangles, bones = [], [], [], []
    with FbxFile(path) as file:
        for name in names:
            parent = file.bone_by_name[name].parent
            if parent and parent!="motion_root":
                bones.extend((names.index(parent),names.index(name)))
        for n in file.nodes:
            mesh = n.GetMesh()
            if mesh is None or n.Visibility.Get()<.99:
                continue
            parent_name = n.GetParent().GetName()
            if parent_name not in names or n.GetName().startswith(("plane_", "guide_", "authored_")):
                continue
            parent = names.index(parent_name)
            base = len(vertices)
            table = mesh.GetControlPoints()
            matrix = fbx_matrix_np(n.EvaluateLocalTransform())
            for i in range(mesh.GetControlPointsCount()):
                p = np.asarray(tuple(table[i])[:3])
                vertices.append((matrix[:3,:3]@p+matrix[:3,3])*file.meters_per_unit)
                parents.append(parent)
            for face in range(mesh.GetPolygonCount()):
                indices = [base+mesh.GetPolygonVertex(face,i) for i in range(mesh.GetPolygonSize(face))]
                triangles.extend(index for i in range(1,len(indices)-1)
                                 for index in (indices[0],indices[i],indices[i+1]))
    if not triangles:
        raise ValueError("The V2 FBX must contain visible meshes")
    return np.asarray(vertices),np.asarray(parents),triangles,bones


def title(label):
    frame = Image.new("RGBA",SIZE)
    draw = ImageDraw.Draw(frame)
    font = lambda n: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",n)
    draw.rectangle((0,0,SIZE[0],50),fill=(15,21,29,255))
    draw.rectangle((0,691,SIZE[0],720),fill=(15,21,29,255))
    draw.line((640,50,640,690),fill=(75,90,107,255))
    draw.text((19,15),label,font=font(18),fill=(234,242,250,255))
    for left,color,caption in ((813,SOURCE_COLOR,"Source FBX"),(1006,V2_COLOR,"V2 FBX")):
        rgb = tuple(round(c*255) for c in color)
        draw.ellipse((left,22,left+10,32),fill=rgb)
        draw.text((left+20,15),caption,font=font(17),fill=rgb)
    draw.text((19,696),"Front 3/4  /  X-Ray Joints",font=font(14),fill=(174,193,211,255))
    draw.text((658,696),"Side  /  X-Ray Joints",font=font(14),fill=(174,193,211,255))
    return frame


def alignment(case, take, v2, names):
    source = rig_record(case/"source-rig.json")
    with np.load(take/"native.npz",allow_pickle=False) as archive:
        points = archive["positions_m"]
        clock = archive["time"]
        node_names = archive["names"].tolist()
    quality = json.loads((take/"quality.json").read_text(encoding="utf-8"))
    scale = quality["root_scale_by_leg"]
    hips = node_names.index(source.slots["Hips"])
    calibrated = quality.get("fk_intent",{}).get("source_proxy_floor_target_units_m")
    if calibrated is not None:
        points = points @ source.basis*scale
        origin = v2[0,names.index("pelvis"),:3,3]
        shift = origin-points[0,hips]
        shift[1] = -calibrated
        points += shift
        parents = [j.parent for j in source.skeleton.joints]
        edges = [j for i,parent in enumerate(parents) if parent for j in (node_names.index(parent),i)]
        return points,edges,clock,{"source_uniform_scale":scale,"source_initial_translation_m":shift.tolist(),
                                    "source_normalized_ground_m":calibrated}
    with np.load(take/"leg-intent.npz",allow_pickle=False) as archive:
        plant = archive["refined_inferred_stance"]
    points = (points-points[0,hips]) @ source.basis*scale
    ankles = [node_names.index(source.slots["Foot_"+side]) for side in "LR"]
    footprint = points[:,ankles,1]
    floor = np.percentile(footprint[plant] if plant.any() else footprint,5)
    y_shift = .083 - floor
    target_origin = v2[0,names.index("pelvis"),:3,3].copy()
    target_origin[1] = y_shift
    points += target_origin
    parents = [node_names.index(p) if p else None for p in
               (source.skeleton.by_name[n].parent for n in node_names)]
    edges = [j for i,parent in enumerate(parents) if parent is not None for j in (parent,i)]
    return points,edges,clock,{"source_uniform_scale":scale,"source_initial_translation_m":target_origin.tolist(),
                               "source_vertical_ankle_reference_m":.083}


def camera_basis(view):
    view = np.asarray(view,dtype=float)
    view /= np.linalg.norm(view)
    right = np.cross([0,1,0],view)
    right /= np.linalg.norm(right)
    return np.stack((right,np.cross(view,right),view))


class Review:
    def __init__(self, mesh_vertices, mesh_tris, raw_count, raw_links, v2_count, v2_links, label):
        self.ctx = gl.create_standalone_context()
        self.ctx.enable(gl.PROGRAM_POINT_SIZE)
        self.fbo = self.ctx.simple_framebuffer(SIZE,components=4)
        self.fbo.use()
        self.program = self.ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        self.mesh = self.track(mesh_vertices,mesh_tris)
        self.source = self.track(raw_count,raw_links)
        self.target = self.track(v2_count,v2_links)
        self.grid = self.track(68,None)
        self.hud = self.ctx.program(vertex_shader=HUD_VERT,fragment_shader=HUD_FRAG)
        self.hud_vao = self.ctx.vertex_array(self.hud,[])
        self.labels = self.ctx.texture(SIZE,4,title(label).tobytes())
        self.labels.filter = gl.NEAREST,gl.NEAREST

    def track(self, count, indices):
        buf = self.ctx.buffer(reserve=12*count,dynamic=True)
        index = self.ctx.buffer(np.asarray(indices,dtype="u4").tobytes()) if indices else None
        content = [(buf,"3f","vertex")]
        return buf,self.ctx.vertex_array(self.program,content,index),self.ctx.vertex_array(self.program,content)

    def draw(self, vao, primitive, color, draw_mode=0, size=1.):
        self.program["color"] = color
        self.program["draw_mode"] = draw_mode
        self.program["dot_size"] = size
        vao.render(primitive)

    def frame(self, mesh, source, v2, center, camera, height, progress):
        self.fbo.clear(.066,.09,.12,1.,depth=1.)
        for slot,data in ((self.mesh,mesh),(self.source,source),(self.target,v2)):
            slot[0].write(np.asarray(data,dtype="f4").tobytes())
        ticks = np.arange(-8,9,dtype=float)*.5
        origin = np.floor(center[[0,2]]*2.)*.5
        grid = np.zeros((68,3))
        for i,t in enumerate(ticks):
            grid[2*i:2*i+2,0] = origin[0]+t
            grid[2*i:2*i+2,2] = origin[1]+np.array([-4.,4.])
            grid[34+2*i:36+2*i,2] = origin[1]+t
            grid[34+2*i:36+2*i,0] = origin[0]+np.array([-4.,4.])
        self.grid[0].write(grid.astype("f4").tobytes())
        for i,basis in enumerate(camera):
            panel, view_height = SIZE[0]//2, SIZE[1]-80
            self.ctx.viewport = (panel*i,29,panel,view_height)
            matrix = np.eye(4,dtype="f4")
            matrix[:3,:3] = basis*np.array([2./(height*panel/view_height),2./height,-.2])[:,None]
            matrix[:3,3] = -matrix[:3,:3] @ center
            self.program["view"].write(matrix.T.tobytes())
            self.ctx.disable(gl.DEPTH_TEST)
            self.ctx.line_width = 1.
            self.draw(self.grid[1],gl.LINES,(.18,.24,.31))
            self.ctx.enable(gl.DEPTH_TEST)
            self.draw(self.mesh[1],gl.TRIANGLES,(.72,.76,.81),1)
            # Both skeletons remain visible through the shaded, depth-tested mesh.
            self.ctx.disable(gl.DEPTH_TEST)
            self.ctx.line_width = 3.
            self.draw(self.target[1],gl.LINES,V2_COLOR)
            self.draw(self.target[2],gl.POINTS,V2_COLOR,2,5.)
            self.ctx.line_width = 2.
            self.draw(self.source[1],gl.LINES,SOURCE_COLOR)
            self.draw(self.source[2],gl.POINTS,SOURCE_COLOR,2,4.)
        self.ctx.viewport = (0,0,*SIZE)
        self.ctx.enable(gl.BLEND)
        self.ctx.blend_func = gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
        self.labels.use()
        self.hud["progress"] = progress
        self.hud_vao.render(gl.TRIANGLES,vertices=3)
        self.ctx.disable(gl.BLEND)
        return self.fbo.read(components=3,alignment=1)


def render(case, limit=None):
    take = case/"000.umf"
    with np.load(take/"v2.npz",allow_pickle=False) as data:
        world, names, true_clock = data["world_m"],data["names"].tolist(),data["time"]
        removed_xz = data["removed_root_xz_m"] if "removed_root_xz_m" in data else None
    points, edges, clock, transform = alignment(case,take,world,names)
    if not np.array_equal(true_clock,clock):
        raise RuntimeError("Video inputs have different timebases")
    pos, index, tri, skel = geometry(case/"v2.fbx",names)
    view = [camera_basis((.38,.13,1.)),camera_basis((1.,.13,.18))]
    joints = world[:,:,:3,3]
    center = joints[:,names.index("pelvis")].copy()
    center[:,1] = np.maximum(.79,center[:,1]+.16)
    height = 2.35
    frames = min(limit,len(clock)) if limit else len(clock)
    label = case.name.split("_",1)[-1]
    if removed_xz is not None:
        points[..., [0,2]] -= (removed_xz-removed_xz[0])[:,None,:]
        transform["source_display_motion"] = "Same horizontal root track removed as in the in-place target"
        label += " / root locked"
    viewer = Review(len(pos),tri,points.shape[1],edges,len(names),skel,label)
    fps = round(1./np.median(np.diff(clock)),4)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    final = case/("compare.sample.mov" if limit else "source-red_v2-blue_xray.mov")
    staging = final.with_suffix(".partial.mov")
    command = [ffmpeg,"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
               "-video_size","1280x720","-framerate",str(fps),"-i","pipe:0","-vf","vflip","-an",
               "-c:v","libx264","-threads","2","-preset","veryfast","-crf","19","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(staging)]
    with subprocess.Popen(command,stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            for i in range(frames):
                driver = world[i,index]
                vertices = (driver[:,:3,:3]@pos[...,None])[...,0] + driver[:,:3,3]
                proc.stdin.write(viewer.frame(vertices,points[i],joints[i],center[i],view,height,(i+1)/frames))
                if (i+1)%900==0 or i+1==frames:
                    print(f"Rendering {i+1}/{frames}",flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Comparison MOV encoding failed")
    staging.replace(final)
    write_json(final.with_suffix(".json"),{"frames":frames,"fps":fps,"viewport":list(SIZE),
               "duration_s":frames/fps,"video":final.name,"mesh":"SDK-imported V2 proxy meshes",
               "xray":"Source red and V2 blue drawn through the mesh, front 3/4 and side",
               **transform})
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("--limit",type=int)
    a = p.parse_args()
    print(render(a.case,a.limit))


if __name__=="__main__":
    main()
