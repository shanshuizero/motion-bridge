"""Public CLI contract. Tests never start a solver or modify the installed desktop."""
import json
import os
import sys
from pathlib import Path

import pytest

from motion_bridge import cli


@pytest.fixture
def dispatch(monkeypatch,tmp_path):
    monkeypatch.setenv('MB_STANDARD_STORE',str(tmp_path/'standards'))
    monkeypatch.setenv('PATH',os.environ.get('PATH',''))
    monkeypatch.setattr(sys,'path',list(sys.path))
    def run(*args):
        monkeypatch.setattr(sys,'argv',['mb',*map(str,args)])
        return cli.main()
    return run


def test_review_still_renders(monkeypatch,tmp_path,dispatch):
    calls=[]
    def fake(fn,args):
        calls.append(args)
        return 1
    def render(*args):
        calls.append(args)
        return 0
    monkeypatch.setattr(cli,'call',fake)
    monkeypatch.setattr(cli,'videos',render)
    source=tmp_path/'input.fbx'
    ref=tmp_path/'mesh.fbx'
    source.touch()
    ref.touch()
    assert dispatch('repair',source,'--solver','stable-biped','--skin-reference',ref,'--html',
                    '--output',tmp_path/'output','--video-workers','2')==1
    assert '--stable-biped' in calls[0] and '--batch' in calls[0]
    assert calls[1]==(tmp_path/'output',ref,2,'both')


def test_dry_run_skips_video(monkeypatch,tmp_path,dispatch):
    monkeypatch.setattr(cli,'call',lambda *_:0)
    monkeypatch.setattr(cli,'videos',lambda *_:pytest.fail('rendered on dry run'))
    ref=tmp_path/'mesh.fbx'
    ref.touch()
    assert dispatch('repair',tmp_path,'--skin-reference',ref,'--output',tmp_path/'out',
                    '--dry-run','--video','both')==0


def test_v2_report_preserves_input(tmp_path,dispatch):
    package=tmp_path/'take.umf'
    package.mkdir()
    for name,data in [('manifest',{'schema':'motion-bridge.motion-package@1'}),
                      ('motion',{'knee':{'unit':'deg'}}),('quality',{'frames':87})]:
        (package/(name+'.json')).write_text(json.dumps(data),encoding='utf8')
    target=tmp_path/'metrics.json'
    assert dispatch('analyze','--umf',package,'--out',target)==0
    assert json.loads(target.read_bytes())['measurements']['knee']['unit']=='deg'
    assert dispatch('analyze','--umf',package,'--out',target)==2


def test_unconfirmed_retarget_stops_before_solve(monkeypatch,tmp_path,dispatch):
    from product import workflow
    monkeypatch.setattr(workflow,'inspect',lambda *_:dict(profile={'confirmed':False}))
    monkeypatch.setattr(workflow,'solve',lambda *_:pytest.fail('accepted without confirmation'))
    src=tmp_path/'sample.fbx'
    src.touch()
    assert dispatch('retarget',src,'--output',tmp_path/'out')==1
    assert (tmp_path/'out/result.json').exists()
