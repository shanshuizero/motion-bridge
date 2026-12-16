"""Blaze control conventions shared by the SDK worker and the Maya connector."""
from hashlib import sha256
import json
import math


SLOTS = {
    "Root_M": "Hips", "Spine1_M": "Spine1", "Chest_M": "Spine3", "Neck_M": "Neck", "Head_M": "Head",
    "HeadEnd_M": "HeadEnd",
}
LIMBS = {}
PARENTS = {"Root_M": None, "Spine1_M": "Root_M", "Chest_M": "Spine1_M",
           "Neck_M": "Chest_M", "Head_M": "Neck_M", "HeadEnd_M": "Head_M"}
for side in "LR":
    for kind, parent, items in (
        ("Arm", "Chest_M", ("Scapula", "Shoulder", "Elbow", "Wrist")),
        ("Leg", "Root_M", ("Hip", "Knee", "Ankle", "Toes", "ToesEnd")),
    ):
        slots = ("Clavicle", "UpperArm", "LowerArm", "Hand") if kind == "Arm" else (
            "Thigh", "Calf", "Foot", "Ball", "Toe")
        nodes = [f"{n}_{side}" for n in items]
        PARENTS.update(zip(nodes, [parent, *nodes[:-1]]))
        SLOTS.update(zip(nodes, (f"{s}_{side}" for s in slots)))
        LIMBS[f"{kind}_{side}"] = nodes[1:] if kind == "Arm" else nodes[:3]

FK = {n: "RootX_M" if n == "Root_M" else "FK" + n
      for n in PARENTS if "End" not in n}


def control_names():
    return [*FK.values(), "FKIKSpine_M", "IKToes_L", "IKToes_R",
            *(prefix+limb for limb in LIMBS for prefix in ("IK", "Pole", "FKIK"))]


def fingerprint(binding):
    return sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def maya_fingerprint(binding):
    """Hash the Maya contract with its native numeric types after a WebView round trip."""
    def scalar(value):
        if type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError("Blaze 绑定含无效的数值")
        # JSON.stringify also collapses signed zero.
        return float(value)+0.0

    def rows(section, fields):
        return {name:{**record,**{field:[scalar(v) for v in record[field]] for field in fields}}
                for name,record in binding[section].items()}

    return fingerprint({**binding,"linear_cm":scalar(binding["linear_cm"]),
                        "deforms":rows("deforms",("offset_cm","joint_orient")),
                        "controls":rows("controls",("rotate_axis",))})
