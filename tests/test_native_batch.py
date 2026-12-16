from types import SimpleNamespace

import pytest

from product.batch_resources import MIB, capacity
from product.native_batch import exclusive, inspect_previous, publish, reports, scan
from product.workflow import file_hash, read_json, write_json


def test_limits_and_recovery():
    opt = SimpleNamespace(workers=8, cpu_percent=60, memory_percent=75, worker_memory_mb=768)
    ram = 16*1024*MIB
    assert capacity(8, 0, ram, ram, opt) == (4, 4)
    assert capacity(28, 0, ram, ram, opt) == (8, 8)
    assert capacity(28, 60, ram, ram, opt) == (8, 0)
    assert capacity(28, 50, ram, ram, opt) == (8, 2)
    assert capacity(28, 10, ram, ram//4, opt) == (8, 0)
    # 1.5 GiB remaining under the threshold. One active file already holds a reservation.
    assert capacity(28, 10, ram, ram//4+1536*MIB, opt, running=1) == (8, 1)
    assert capacity(28, 10, ram, ram, opt, running=8) == (8, 0)


def test_recursive_flattening_and_lock(tmp_path):
    ref = tmp_path/"skin.fbx"
    output = tmp_path/"out"
    other = tmp_path/"nested"
    other.mkdir()
    with exclusive(output):
        with pytest.raises(ValueError):
            with exclusive(output):
                pytest.fail("second supervisor acquired the output")
    with exclusive(output):
        for f in (ref, output/"old.fbx", other/"a.FBX", tmp_path/"a.fbx", tmp_path/"b.fbx"):
            f.touch()
        pairs = scan([tmp_path, other], output, ref)
        assert pairs == scan([other, tmp_path], output, ref)
        assert len({dst for _, dst in pairs}) == len(pairs) == 3
        assert all(dst.name.endswith("_fit.fbx") for _, dst in pairs)
        assert (tmp_path/"b.fbx", output/"b_fit.fbx") in pairs
    with pytest.raises(ValueError):
        scan([tmp_path], tmp_path, ref)


def make_job(tmp_path, review_only=False):
    src = tmp_path/"a.fbx"
    src.write_bytes(b"source")
    dst = tmp_path/"out"/"a_fit.fbx"
    stage = tmp_path/"result"
    stage.mkdir()
    if not review_only:
        (stage/"repaired.fbx").write_bytes(b"solved")
    write_json(stage/"quality.json", dict(source=str(src), source_sha256=file_hash(src),
                                          decision="review" if review_only else "repaired"))
    return src, dst


def test_resume_and_protect_modified_output(tmp_path):
    src, dst = make_job(tmp_path)
    source_hash, old_hash, cached = inspect_previous(src, dst, "config")
    assert old_hash is cached is None
    q = publish(tmp_path, src, dst, source_hash, old_hash, "config")
    assert dst.read_bytes() == b"solved"
    assert inspect_previous(src, dst, "config")[2] == q
    assert inspect_previous(src, dst, "other")[2] is None
    src.write_bytes(b"changed")
    assert inspect_previous(src, dst, "config")[2] is None
    dst.write_bytes(b"manual edits")
    with pytest.raises(ValueError):
        inspect_previous(src, dst, "config")


def test_review_without_fbx_and_pending(tmp_path):
    src, dst = make_job(tmp_path, True)
    q = publish(tmp_path, src, dst, file_hash(src), None, "test")
    assert not dst.exists()
    assert inspect_previous(src, dst, "test")[2] == q
    rows = {src: q}
    assert reports(dst.parent, [(src,dst)], rows, {}) == 1
    assert read_json(dst.parent/"summary.json")["review_without_fbx"] == 1
    assert reports(dst.parent, [(src,dst)], {}, {}) == 2
    assert reports(dst.parent, [(src,dst)], {}, {"interrupted":True}) == 130


def test_interrupted_publication_requires_retry(tmp_path):
    src, dst = make_job(tmp_path)
    q = publish(tmp_path, src, dst, file_hash(src), None, "test")
    path = dst.parent/"qa"/dst.stem/"quality.json"
    write_json(path, dict(q, pending_previous_sha256=q["output_sha256"], output_sha256="new"))
    assert inspect_previous(src, dst, "test")[2] is None

