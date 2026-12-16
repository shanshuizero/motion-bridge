"""Compare shared parent/child graph messages with the linear ranker on historical silver profiles."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from fbxpipe.core import FbxFile, time_from_ticks, q_from_fbx_matrix
from fbxpipe.alignment import CHAINS
from rig_v2.mapping import ROLES, REQUIRED, fit, infer, load_examples
from research.native_repair_corpus import ROOT, graph_id, write_json


def messages(row, library):
    sk = row["skeleton"]
    x = row["features"]
    with FbxFile(library/row["file"],motion_only=True) as fb:
        ticks = fb.sample_ticks(fb.take())
        sample = [time_from_ticks(ticks[i]) for i in np.unique(np.linspace(0,len(ticks)-1,24).astype(int))]
        amplitudes = []
        for name in sk.names:
            node = fb.bone_by_name[name].node
            q = np.asarray([q_from_fbx_matrix(node.EvaluateLocalTransform(t)) for t in sample])
            amp = 2*np.arccos(np.clip(np.abs(q @ q[0]),0,1))/np.pi
            amplitudes.append([np.median(amp),np.max(amp)])
    x = np.column_stack((x,amplitudes))
    p = np.zeros_like(x)
    children = np.zeros_like(x)
    degree = np.zeros(len(x))
    for i,joint in enumerate(sk.joints):
        if joint.parent is not None:
            j = sk.index[joint.parent]
            p[i] = x[j]
            children[j] += x[i]
            degree[j] += 1
    return np.column_stack((x,p,children/np.maximum(degree[:,None],1)))


def graph_fit(rows):
    x=np.concatenate([r["messages"] for r in rows])
    y=np.concatenate([r["labels"] for r in rows])
    center=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    x=np.clip((x-center)/scale,-8,8)
    gen=np.random.default_rng(43)
    w=gen.normal(0,.4/np.sqrt(x.shape[1]),(x.shape[1],40))
    v=gen.normal(0,.02,(40,len(ROLES)))
    bias=np.zeros(len(ROLES))
    # Class-balanced squared error keeps the score scale compatible with path decoding.
    weights=1+8*y
    for _ in range(100):
        h=np.tanh(x@w)
        delta=(h@v+bias-y)*weights/len(y)
        dw=x.T@((delta@v.T)*(1-h*h))
        w-=.045*(dw+.001*w)
        v-=.045*(h.T@delta+.001*v)
        bias-=.045*delta.sum(0)
    return dict(w=w,v=v,bias=bias,center=center,scale=scale)


def rank(x,model):
    h=np.tanh(np.clip((x-model["center"])/model["scale"],-8,8)@model["w"])
    return h@model["v"]+model["bias"]


def compare(mapping,row):
    slots={s:n for n,s in mapping.items()}
    expected=row["slots"]
    critical={s:n for s,n in expected.items() if s in REQUIRED}
    return dict(labels=len(critical),emitted=sum(s in slots for s in critical),
                correct=sum(slots.get(s)==n for s,n in critical.items()),
                whole_chains=sum(all(slots.get(s)==expected[s] for s in chain) for chain in CHAINS.values()),
                errors={s:slots[s] for s,n in critical.items() if s in slots and slots[s]!=n})


def run(folder):
    library=ROOT/"new_animation_lib"
    rows=load_examples(library,ROOT/"umf-data/motion-bridge-adv-rig-batch-20261120")
    for r in rows:
        r["messages"]=messages(r,library)
        r["tree"]=graph_id(r["skeleton"])
    all_results=[]
    for fam in sorted({r["family"] for r in rows}):
        test=[r for r in rows if r["family"]==fam]
        trees={r["tree"] for r in test}
        train=[r for r in rows if r["family"]!=fam and r["tree"] not in trees]
        base=fit(train)
        new=graph_fit(train)
        for r in test:
            old,_=infer(r["skeleton"],base,allow_partial=True,use_relations=False)
            candidate,_=infer(r["skeleton"],None,allow_partial=True,node_scores=rank(r["messages"],new))
            all_results.append(dict(source=r["file"],family=fam,tree=r["tree"],training_topologies=len(train),
                                    baseline=compare(old,r),graph=compare(candidate,r)))
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"graph-ranker-candidate.npz",**graph_fit(rows),roles=ROLES,
                        schema="native-graph-ranker@1",label_source="historical_silver")
    totals={k:{field:sum(r[k][field] for r in all_results) for field in ("labels","emitted","correct","whole_chains")}
            for k in ("baseline","graph")}
    write_json(folder/"graph-comparison.json",dict(held_out=all_results,totals=totals,
               label_source="historical_silver",release_eligible=False,topologies=len(rows),
               families=dict(Counter(r["family"] for r in rows))))
    print(totals)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)

