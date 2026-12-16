import numpy as np
import pytest
from rig_v2.native_contacts import solve_offsets
from rig_v2.native_stable import window_metrics
from product.native_repair import validate_options


def test_slide_not_frozen_by_overlapping_stance():
    t=np.arange(121)/120
    locked=(t>.52)&(t<.92)
    step=np.zeros((120,2))
    step[12:34,0]=.25/120
    step[68:90,0]=1.9/120
    steps={"R":step}
    windows=[("R",12,35),("R",50,96)]
    y=solve_offsets(t,steps,windows,locked,None,lambda move:True)
    assert np.max(abs(y[locked]))==0.
    post=window_metrics({"R":step+np.diff(y[:,[0,2]],axis=0)},t,windows)
    assert post[0]<.18 and post[1]<=window_metrics(steps,t,windows)[1]+1e-9


def test_clearance_and_budget_rejection():
    t=np.arange(121)/120
    y=.021-.048*np.exp(-((t-.5)/.11)**2)
    def fit(allow):
        return solve_offsets(t,{},[],np.zeros(len(t),bool),y,lambda move:allow)
    h=fit(True)
    assert (h[:,1]+y).min()>.0005
    assert h[0,1]==0. and np.all(h[:,[0,2]]==0.)
    assert not fit(False).any()
    with pytest.raises(ValueError):
        solve_offsets(t,{},[],np.zeros(len(t),bool),y-.20,lambda move:True)


def test_gear_only_for_explicit_source_hashes():
    with pytest.raises(ValueError):
        validate_options(dict(legpad_sources=["Catcher*"],stable_biped=True))
    with pytest.raises(ValueError):
        validate_options(dict(legpad_sources=["0"*64],stable_biped=False))

