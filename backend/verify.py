"""Compare every installed file with the portable ZIP and test a loopback job."""
import argparse
from pathlib import Path
import time
import hashlib
import json
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request,ProxyHandler,build_opener
from urllib.error import HTTPError
from zipfile import ZipFile

def check_dist(dist,app):
    for row in (dist/'SHA256SUMS.txt').read_text().splitlines():
        checksum,name=row.split('  ',1)
        h=hashlib.sha256()
        with (dist/name).open('rb') as stream:
            for chunk in iter(lambda:stream.read(1048576),b''):
                h.update(chunk)
        if checksum!=h.hexdigest():
            raise ValueError(name)
    with ZipFile(next(dist.glob('MotionBridge-Wheels-*.zip'))) as z:
        if z.testzip() is not None:
            raise ValueError('offline wheels damaged')
        wheel=next(dist.glob('*.whl'))
        if z.read('wheels/'+wheel.name)!=wheel.read_bytes():
            raise ValueError('wheel mismatch')
    with ZipFile(next(dist.glob('MotionBridge-CLI-*.zip'))) as z:
        for item in z.namelist():
            file=app/Path(item).relative_to('MotionBridge-CLI')
            with z.open(item) as archived,file.open('rb') as installed:
                while True:
                    data=archived.read(1048576)
                    if installed.read(1048576)!=data:
                        raise ValueError(file)
                    if not data:
                        break
        print('Verified all release hashes and',len(z.namelist()),'installed files',flush=True)

def service(app,source):
    with TemporaryDirectory(dir=app.parent) as d:
        home=Path(d)
        connection=home/'connection.json'
        proc=subprocess.Popen([app/'python/python.exe','-I','-B','-X','utf8','-m','motion_bridge',
            'serve','--project',home/'jobs','--discovery',connection,'--port','0'],cwd=home,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            limit=time.monotonic()+120
            while not connection.exists():
                if proc.poll() is not None:
                    raise RuntimeError((proc.returncode,proc.stdout.read().decode('utf8',errors='replace')))
                if time.monotonic()>limit:
                    raise ValueError('No discovery file')
                time.sleep(.2)
            info=json.loads(connection.read_bytes())
            if info['pid']!=proc.pid or not info['url'].startswith('http://127.0.0.1:'):
                raise ValueError('Unexpected service identity')
            client=build_opener(ProxyHandler({}))
            def request(path,data=None,auth=True):
                headers={'Content-Type':'application/json'}
                if auth:
                    headers['Authorization']='Bearer '+info['token']
                body=json.dumps(data).encode() if data is not None else None
                with client.open(Request(info['url']+path,body,headers),timeout=10) as r:
                    return json.load(r)
            try:
                request('/health',auth=False)
                raise ValueError('Unauthenticated request unexpectedly succeeded')
            except HTTPError as exc:
                if exc.code!=401:
                    raise
            print('HTTP health',request('/health')['version'],flush=True)
            job=request('/jobs',{'action':'inspect','inputs':{'source':str(source)}})['job']
            while time.monotonic()<limit:
                status=request('/jobs/'+job)
                if status['state'] in ('failed','done'):
                    break
                time.sleep(.25)
            if status['state']!='done':
                raise RuntimeError(status)
            result=request('/jobs/'+job+'/files/result.json')
            if not result.get('profile'):
                raise ValueError('Missing profile')
            print('HTTP inspected mapping slots',len(result['profile']['mapping']),flush=True)
            request('/shutdown',{})
            if proc.wait(timeout=12)!=0 or connection.exists():
                raise ValueError('Failed service shutdown')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('app',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('--dist',type=Path,default=Path(__file__).resolve().parents[1]/'dist/1.0.0')
    a=p.parse_args()
    service(a.app.resolve(),a.source.resolve(strict=True))
    check_dist(a.dist,a.app.resolve())
