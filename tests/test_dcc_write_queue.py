"""A pending animation-layer write blocks duplicate apply and stale timeline input."""
import pytest

from product.service import Projects, atomic_json


def test_apply_coalesces_until_the_host_reports_completion(tmp_path):
    service = Projects(tmp_path)
    session = service.register({"host":"maya","scene":"blaze.mb"})["session"]
    for job in ("a"*32,"b"*32):
        result = tmp_path/job/"result"
        result.mkdir(parents=True)
        atomic_json(result/"bake-plan.json",{"host":"maya","scene":"blaze.mb","session":session})

    def send(event,sender="desktop",**payload):
        return service.dcc_event({"session":session,"sender":sender,"event":event,"payload":payload})

    job = "a"*32
    ack = send("apply",job=job)
    assert send("apply",job=job) == {**ack,"status":"writing"}
    assert send("frame",seconds=1) == {**ack,"status":"writing"}
    with pytest.raises(ValueError,match="正在应用"):
        send("apply",job="b"*32)
    send("response","host",action="apply_progress",job=job,progress=25)
    assert service.sessions[session]["writing_job"] == job
    send("response","host",action="apply",job=job,error="取消")
    assert "writing_job" not in service.sessions[session]
    send("apply",job=job)
    send("response","host",action="apply",job=job,result={"layer":"MotionBridge"})
    assert "writing_job" not in service.sessions[session]
    assert (tmp_path/job/"result/writeback.json").is_file()
