"""Build an isolated backend wheel without packaging experiments, jobs or user data."""
from stage import *
from tempfile import TemporaryDirectory
import argparse

def copy(source, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)

def wheel():
    DIST.mkdir(parents=True,exist_ok=True)
    WHEELS.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as tmp:
        target=Path(tmp)
        pkg=target/'motion_bridge'
        engine=pkg/'_engine'
        copy(PACK/'pyproject.toml',target/'pyproject.toml')
        for f in (ROOT/'motion_bridge').glob('*.py'):
            copy(f,pkg/f.name)
        for folder in ['fbxpipe','rig_v2','product','umf','schema']:
            for f in (ROOT/folder).iterdir():
                if f.suffix in ('.json','.py'):
                    copy(f,engine/folder/f.name)
        for module in ('native_skeleton_video','native_mesh_batch','compose_posture_test','compose_inbetweens'):
            rel='research/'+module+'.py'
            copy(ROOT/rel,engine/rel)
        (engine/'research/__init__.py').touch()
        assets=engine/'product-assets'
        for name in ['joint-ranker-quality-v2.npz','orientation-policy-quality-v2.npz']:
            copy(ROOT.parent/'retarget_anims'/name,assets/name)
        for name in ['rig.json','unified_biped_reference.fbx','unified_biped_reference_maya_cm.fbx']:
            copy(ROOT.parent/'base_joint/unified_biped_v2'/name,assets/name)
        for name in ['rig.json','base_human_skeleton_tpose.fbx','base_human_skeleton_tpose_maya_cm.fbx','standard.json']:
            copy(ROOT.parent/'base_joint/base_human_skeleton'/name,assets/'base_human_skeleton'/name)
        for name in ['chain-dynamics.onnx','forecast-report.json','feature-normalization.npz']:
            copy(ROOT/'desktop/src-tauri/resources/engine/product-assets/motion-forecast'/name,
                 assets/'motion-forecast'/name)
        run(sys.executable,'-m','pip','wheel','--no-index','--disable-pip-version-check',
            '--no-deps','--no-build-isolation','-w',DIST,target)
    copy(DIST/WHEEL,WHEELS/WHEEL)
    with ZipFile(DIST/WHEEL) as z:
        assert not any(x.endswith(('.exe','.pyd','.dll')) for x in z.namelist())
        assert len([x for x in z.namelist() if x.endswith('.fbx')])==4
        if BIN.exists():
            z.extractall(SITE)
    if BIN.exists():
        copy(PACK/'mb.cmd',APP/'mb.cmd')
        run(BIN/'python.exe','-I','-B','-X','utf8','-m','motion_bridge','doctor','--video')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('steps',nargs='+',choices=['download','runtime','wheel','bundle'])
    for step in p.parse_args().steps:
        if step=='download':
            run(sys.executable,'-m','pip','download','--only-binary=:all:','--dest',WHEELS,
                '-r',PACK/'requirements-win310.txt')
        if step=='runtime':runtime()
        if step=='wheel':wheel()
        if step=='bundle':
            from release import bundle
            bundle()

if __name__=='__main__':
    main()
