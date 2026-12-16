"""Stage the approved Windows runtime, not the user's site packages."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv, subprocess, sys, shutil, hashlib, base64, io, os

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT.parent/'work'
BUILD=WORK/'mb-release-1'
PY=WORK/'motion-bridge-toolchain/runtime310'
WHEELS=BUILD/'wheels'
DIST=ROOT/'dist/1.0.0'
APP=BUILD/'MotionBridge-CLI'
BIN=APP/'python'
SITE=BIN/'Lib/site-packages'
PACK=ROOT/'backend'
SDK='fbx-2020.3.9'
SDK_INFO=SDK+'.dist-info'
TAG='cp310-none-win_amd64'
WHEEL='motion_bridge-1.0.0-py3-none-any.whl'

def run(*args):
    subprocess.run([str(x) for x in args],check=True)

def sdk_wheel():
    """Preserve the licensed internal CPython binding. Verify original RECORD before staging."""
    site=PY/'Lib/site-packages'
    manifest=site/SDK_INFO/'RECORD'
    meta={n:(digest,size) for n,digest,size in csv.reader(manifest.open(encoding='utf8'))}
    record=io.StringIO(newline='')
    writer=csv.writer(record)
    with ZipFile(WHEELS/f'{SDK}-{TAG}.whl','w',ZIP_DEFLATED) as wheel:
        for n in ['fbx.cp310-win_amd64.pyd',SDK_INFO+'/METADATA',SDK_INFO+'/WHEEL']:
            data=(site/n).read_bytes()
            digest='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
            if meta[n]!=(digest,str(len(data))):
                raise ValueError('FBX SDK RECORD mismatch '+n)
            wheel.writestr(n,data)
            writer.writerow([n,digest,len(data)])
        writer.writerow([SDK_INFO+'/RECORD','',''])
        wheel.writestr(SDK_INFO+'/RECORD',record.getvalue())

def runtime():
    WHEELS.mkdir(exist_ok=True,parents=True)
    sdk_wheel()
    if BIN.exists():
        raise FileExistsError('Re-use the runtime with stage.py wheel or choose a fresh build directory')
    BIN.mkdir(parents=True)
    for f in PY.iterdir():
        if f.is_file() and f.suffix in ('.dll','.exe','.txt'):
            shutil.copy2(f,BIN)
    for folder in ['Lib','DLLs']:
        shutil.copytree(PY/folder,BIN/folder,ignore=shutil.ignore_patterns(
          '__pycache__','*.pyc','site-packages','test','tests','idlelib','tkinter','turtledemo',
          'ensurepip','*.pdb','*.lib','_test*','_tkinter*','tcl86t.dll','tk86t.dll'))
    run(sys.executable,'-m','pip','install','--disable-pip-version-check','--no-index','--no-compile',
        '--target',SITE,'--find-links',WHEELS,'-r',PACK/'requirements-win310.txt','fbx==2020.3.9')
    tools=APP/'tools'
    tools.mkdir(exist_ok=True)
    for tool in ('ffmpeg.exe','ffprobe.exe'):
        shutil.copy2(shutil.which(tool),tools)
    run(BIN/'python.exe','-I','-B','-c','import numpy,fbx,scipy,onnxruntime,moderngl,av,PIL,pygltflib;print("Runtime OK")')

if __name__=='__main__' and sys.argv[1:]==['runtime']:
    runtime()
