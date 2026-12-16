"""Map weighted Biped helpers for reference-mesh inspection of native animation."""
import numpy as np


def skin_drivers(f,targets,rest,parents,reference_meters_per_unit):
    """Resolve reference-skin influences by source ancestry and local rest transform.

    Source and reference must use the same axes and unit. The optional Biped twist
    channels can have permuted names. Unresolved influences follow their calibrated parent.
    """
    if abs(f.meters_per_unit-reference_meters_per_unit)>1.e-10:
        raise ValueError("Source and reference units differ")
    transforms={}
    decisions={}
    authored_rest=f.rest_global_matrices()
    children={}
    for b in f.bones:children.setdefault(b.parent,[]).append(b.name)
    def resolve(name):
        if name not in transforms:
            parent=parents[name]
            if "twist" in name.lower() and parent is not None:
                bone,offset=resolve(parent)
                local=np.linalg.solve(rest[parent],rest[name])
                options=[]
                if np.allclose(offset,np.eye(4)) and decisions.get(parent,{}).get("method")!="reference_local":
                    for child in children.get(bone.GetName(),[]):
                        if "twist" not in child.lower():continue
                        source_local=np.linalg.solve(authored_rest[bone.GetName()],authored_rest[child])
                        if (np.linalg.norm(source_local[:3,3]-local[:3,3])*reference_meters_per_unit<.0015 and
                                np.linalg.norm(source_local[:3,:3]-local[:3,:3])<.075):
                            options.append(child)
                selected=name if name in options else options[0] if len(options)==1 else None
                if selected is not None:
                    transforms[name]=(f.bone_by_name[selected].node,np.eye(4))
                    method="verified_parent_and_rest"
                else:
                    transforms[name]=(bone,offset@local)
                    method="reference_local"
                decisions[name]=dict(target_parent=parent,named_source_parent=f.bone_by_name[name].parent if name in f.bone_by_name else None,
                                     driver=selected,method=method)
            elif name in f.bone_by_name:
                transforms[name]=(f.bone_by_name[name].node,np.eye(4))
            else:
                bone,offset=resolve(parent)
                transforms[name]=(bone,offset@np.linalg.solve(rest[parent],rest[name]))
        return transforms[name]
    for name in targets:resolve(name)
    return transforms,decisions
