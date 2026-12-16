import os, sys
import maya.standalone
maya.standalone.initialize(name="python")
import maya.cmds as cmds
import maya.mel as mel
argv = sys.argv[sys.argv.index("--")+1:]
in_fbx, out_fbx = argv[0], argv[1]
cmds.loadPlugin("fbxmaya", quiet=True)
cmds.file(in_fbx, i=True, type="FBX", ignoreVersion=True, renameAll=True)
print("JOINTS", len(cmds.ls(type="joint") or []), "MESHES", len(cmds.ls(type="mesh") or []))
try:
    mel.eval('FBXExport -f "%s"' % out_fbx.replace("\\","/"))
    print("EXPORT_EXISTS", os.path.exists(out_fbx), os.path.getsize(out_fbx) if os.path.exists(out_fbx) else 0)
except Exception as e:
    print("EXPORT_ERR", repr(e))
