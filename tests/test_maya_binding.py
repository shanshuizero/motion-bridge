"""Maya calibration signatures must survive the WebView JSON bridge."""
from product.blaze import fingerprint, maya_fingerprint


def test_maya_binding_survives_webview_number_roundtrip():
    native = {
        "linear_cm": 1.0, "up": "y",
        "deforms": {"Hip_L": {"path": "|Hip_L", "offset_cm": [0.0, -0.0, 3.14],
                             "joint_orient": [0.0, 90.0, 0.0]}},
        "controls": {"FKHip_L": {"path": "|FKHip_L", "order": 0, "rotate_axis": [0.0, -0.0, 0.0],
                                "writable": ["rx", "ry", "rz"]}},
    }
    browser = {
        "linear_cm": 1, "up": "y",
        "deforms": {"Hip_L": {"path": "|Hip_L", "offset_cm": [0, 0, 3.14],
                             "joint_orient": [0, 90, 0]}},
        "controls": {"FKHip_L": {"path": "|FKHip_L", "order": 0, "rotate_axis": [0, 0, 0],
                                "writable": ["rx", "ry", "rz"]}},
    }
    assert fingerprint(native) != fingerprint(browser)
    assert maya_fingerprint(native) == maya_fingerprint(browser)
    browser["deforms"]["Hip_L"]["offset_cm"][2] += .000001
    assert maya_fingerprint(native) != maya_fingerprint(browser)
