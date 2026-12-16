"""Calibrated, name-independent matching of homologous joint trees."""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
import json
from pathlib import Path

import numpy as np


def intermediate_joint(skeleton, points, start, end):
    """Infer a single articulated middle joint between two independently identified endpoints."""
    middle=skeleton.by_name[end].parent
    if middle is None or skeleton.by_name[middle].parent!=start or skeleton.children(middle)!=[end]:
        return None
    a,b,c=points[[skeleton.index[n] for n in (start,middle,end)]]
    rays=np.array([a-b,c-b])
    lengths=np.linalg.norm(rays,axis=1)
    if min(lengths)<1e-8 or min(lengths)/max(lengths)<.4:
        return None
    interior=float(np.degrees(np.arccos(np.clip(np.dot(*rays)/np.prod(lengths),-1.,1.))))
    if not 30.<interior<168.:
        return None
    return middle,dict(start=start,end=end,interior_deg=interior,
                       segment_ratio=float(lengths[0]/lengths[1]))


def reference(skeleton, mapping, family, digest):
    """Capture a validated source-to-slot map without storing source bone names."""
    return dict(family=family, source_sha256=digest,
                parents=[skeleton.index.get(j.parent,-1) for j in skeleton.joints],
                offsets=[j.rest_t.tolist() if j.parent else [0.,0.,0.] for j in skeleton.joints],
                slots=[mapping.get(j.name) for j in skeleton.joints])


class Relations:
    def __init__(self, parents, offsets):
        self.children=defaultdict(list)
        for i,p in enumerate(parents):
            self.children[p].append(i)
        self.shape={}
        def visit(i):
            key="("+ "".join(sorted(visit(j) for j in self.children[i])) +")"
            self.shape[i]=key
            return key
        self.tree=visit(-1)
        edges=np.array(offsets,dtype=float,copy=True)
        edges[self.children[-1]]=0
        lengths=np.linalg.norm(edges,axis=1)
        scale=np.linalg.norm(lengths)/np.sqrt(len(lengths))
        self.edges=edges/max(scale,1e-12)
        self.lengths=np.linalg.norm(self.edges,axis=1)
        self.directions=self.edges/np.maximum(self.lengths[:,None],1e-12)
        self.openings={}
        for i,p in enumerate(parents):
            # All sibling rays originate at one parent and use its local coordinate frame.
            others=[j for j in self.children[p] if j!=i and self.lengths[j]>1e-6]
            cosine=self.directions[others]@self.directions[i]
            values=zip((self.shape[j] for j in others),np.degrees(np.arccos(np.clip(cosine,-1,1))))
            self.openings[i]=np.asarray([v for _,v in sorted(values)])

    def errors(self, i, other, j):
        length=max(self.lengths[i],other.lengths[j],.05)
        pos=float(np.linalg.norm(self.edges[i]-other.edges[j])/length)
        if min(self.lengths[i],other.lengths[j])<1e-6:
            direction=0. if max(self.lengths[i],other.lengths[j])<1e-6 else 180.
        else:
            direction=float(np.degrees(np.arccos(np.clip(self.directions[i]@other.directions[j],-1,1))))
        a,b=self.openings[i],other.openings[j]
        opening=float(np.max(abs(a-b),initial=0.)) if a.shape==b.shape else 180.
        return pos,direction,opening


@lru_cache(maxsize=1)
def profiles():
    raw=json.loads(Path(__file__).with_name("relative-mapping-profiles.json").read_bytes())
    if raw["schema"]!="motion-bridge.relative-mapping@1":
        raise ValueError("Unknown relative mapping profile version")
    return [(r,Relations(r["parents"],r["offsets"])) for r in raw["profiles"]]


def match(skeleton):
    refs=[(r,t) for r,t in profiles() if len(r["parents"])==len(skeleton.names)]
    if not refs:
        return None
    current=Relations([skeleton.index.get(j.parent,-1) for j in skeleton.joints],
                      [j.rest_t for j in skeleton.joints])
    accepted=[]
    rejected=[]
    for profile,ref in refs:
        if current.tree!=ref.tree:
            continue
        slots=profile["slots"]
        pairs=[(-1,-1)]
        evidence={}
        mapping={}
        margins=[]
        failure=None
        for a,b in pairs:
            groups=defaultdict(list)
            for i in ref.children[a]:
                groups[ref.shape[i]].append(i)
            for shape,src in groups.items():
                dst=[j for j in current.children[b] if current.shape[j]==shape]
                if len(dst)>6:
                    failure="too_many_equivalent_branches"
                    break
                errors={(i,j):ref.errors(i,current,j) for i in src for j in dst}
                costs={k:.50*p+.35*d/90.+.15*u/90. for k,(p,d,u) in errors.items()}
                options=sorted((sum(costs[i,j] for i,j in zip(src,order))/len(src),order)
                               for order in permutations(dst))
                if len(options)>1:
                    margin=options[1][0]-options[0][0]
                    margins.append(float(margin))
                    if margin<.035:
                        failure="ambiguous_sibling_assignment"
                        break
                for i,j in zip(src,options[0][1]):
                    pos,direction,opening=errors[i,j]
                    if not np.isfinite([pos,direction,opening]).all() or pos>.25 or direction>18 or opening>18:
                        failure="relative_geometry_outside_calibration"
                        break
                    pairs.append((i,j))
                    if slots[i]:
                        n=skeleton.names[j]
                        mapping[n]=slots[i]
                        evidence[slots[i]]=dict(node=n,relative_offset_error=pos,parent_axis_deg=direction,
                                                sibling_angle_error_deg=opening)
                if failure:
                    break
            if failure:
                break
        trace=dict(family=profile["family"],reference_sha256=profile["source_sha256"],
                   mapping_method="calibrated_relative_geometry",relative_evidence=evidence,
                   min_branch_margin=min(margins,default=None))
        if failure:
            rejected.append(dict(trace,reason=failure))
        else:
            accepted.append((mapping,trace))
    if accepted and all(m==accepted[0][0] for m,_ in accepted):
        return accepted[0]
    if rejected or accepted:
        return {},dict(mapping_method="relative_geometry_review",requires_review=True,
                       error="关节相对位置、夹角或对称分支无法唯一匹配，请确认映射。",
                       reasons=[x["reason"] for x in rejected] or ["conflicting_reference_profiles"])
    return None
