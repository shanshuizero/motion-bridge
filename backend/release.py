"""Create internal, user-scope NSIS, offline wheelhouse and portable packages."""
from stage import *
from concurrent.futures import ThreadPoolExecutor
import json

def files(d):
    return sorted(f for f in d.rglob('*') if f.is_file() and '__pycache__' not in f.parts
                  and f.suffix not in {'.pyc','.pyo'} and not f.is_relative_to(SITE/'bin'))

def installer(appfiles):
    dirs=set()
    lines=[]
    for f in appfiles:
        rel=f.relative_to(APP)
        dirs.update(d for d in rel.parents if d.parts)
        lines.append('Delete "$INSTDIR\\'+str(rel).replace('$','$$')+'"')
    for d in sorted(dirs,key=lambda p:(len(p.parts),str(p)),reverse=True):
        lines.append('RMDir "$INSTDIR\\'+str(d).replace('$','$$')+'"')
    (BUILD/'remove-installed.nsh').write_text('\n'.join(lines),encoding='utf-8-sig')
    exe=DIST/'MotionBridge-Backend-1.0.0-x64-setup.exe'
    template=(PACK/'setup.nsi').read_text(encoding='utf8')
    script=template.replace('MB_SETUP_PATH',str(exe)).replace('MB_APP_PATH',str(APP))
    script=script.replace('File /r ', 'File /r /x __pycache__ /x *.pyc /x *.pyo /x bin ')
    (BUILD/'setup.nsi').write_text(script,encoding='utf-8-sig')
    compiler=Path(os.environ.get("MAKENSIS",Path(os.environ["LOCALAPPDATA"])/"tauri/NSIS/makensis.exe"))
    run(compiler,'/V2',BUILD/'setup.nsi')

def portable(appfiles):
    with ZipFile(DIST/'MotionBridge-CLI-1.0.0-win-x64.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for f in appfiles:
            z.write(f,f.relative_to(APP.parent).as_posix())

def offline():
    with ZipFile(DIST/'MotionBridge-Wheels-1.0.0-cp310-win-x64.zip','w') as z:
        for f in sorted(WHEELS.glob('*.whl')):
            z.write(f,'wheels/'+f.name)
        z.write(PACK/'README.txt','README.txt')
        z.write(PACK/'requirements-win310.txt','requirements-win310.txt')

def bundle():
    if not (SITE/'motion_bridge').is_dir():
        raise ValueError("Run build.py runtime wheel first")
    shutil.copy2(PACK/'README.txt',APP)
    shutil.copy2(PACK/'README.txt',DIST)
    appfiles=files(APP)
    if any('bin' in x.relative_to(APP).parts for x in appfiles):
        raise ValueError('Unexpected bin folder')
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(offline),pool.submit(portable,appfiles),pool.submit(installer,appfiles)]
        for j in jobs:
            j.result()
    sums=[]
    for f in sorted(DIST.iterdir()):
        if f.suffix.lower() in ('.whl','.zip','.exe') or f.name=='README.txt':
            h=hashlib.sha256()
            with f.open('rb') as src:
                for b in iter(lambda:src.read(1024*1024),b''):
                    h.update(b)
            sums.append(h.hexdigest()+'  '+f.name)
    (DIST/'SHA256SUMS.txt').write_text('\n'.join(sums)+'\n',encoding='ascii')
    print('\n'.join(sums))
