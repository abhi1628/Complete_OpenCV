"""Convert the Keras emotion model (face_model.h5) to ONNX so cv2.dnn can run it.

    pip install h5py onnx
    python convert_model.py path/to/face_model.h5          # writes models/emotion_cnn.onnx

OpenCV 5 cannot read Keras or TensorFlow files, and installing TensorFlow (~600 MB) only to run a
340 k-parameter network is a lot. This script reads the layer list and weights straight from the
HDF5 file and writes the same network as an ONNX graph. It handles the layer types used in the
three training notebooks: Conv2D, BatchNormalization, Activation (relu, softmax), MaxPooling2D,
Dropout, Flatten and Dense, in a Sequential model with 'valid' or 'same' padding.

Two details matter for getting identical outputs:
  * Keras stores images as NHWC, ONNX/OpenCV as NCHW. Conv kernels are transposed from HWIO to OIHW,
    and before Flatten the tensor is transposed back to NHWC so the 2048 values come out in the
    order the Dense layer was trained on.
  * Each BatchNormalization is folded into the layer before it (w' = w * g / sqrt(var + eps),
    b' = (b - mean) * g / sqrt(var + eps) + beta), which is exact at inference time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_keras(path: Path):
    import h5py

    with h5py.File(path, "r") as f:
        config = json.loads(f.attrs["model_config"])
        weights = {}
        group = f["model_weights"]

        def grab(name, obj):
            if hasattr(obj, "shape"):
                layer = name.split("/")[0]
                key = name.split("/")[-1].split(":")[0]
                weights.setdefault(layer, {})[key] = np.array(obj, np.float32)

        group.visititems(grab)
    return config["config"]["layers"], weights


def convert(h5: Path, out: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    layers, weights = load_keras(h5)
    nodes, inits = [], []
    x = "input"   # 1 x 1 x 48 x 48, grey values 0-255 (the notebooks did not rescale)
    pending = None  # the last Conv/Dense node, so a following BatchNorm can be folded into it

    def const(name, value):
        inits.append(numpy_helper.from_array(value.astype(np.float32), name))
        return name

    for i, layer in enumerate(layers):
        kind, cfg = layer["class_name"], layer["config"]
        name = cfg.get("name", f"l{i}")
        y = f"{name}_out"
        if kind == "InputLayer":
            continue
        if kind == "Conv2D":
            w = weights[name]["kernel"].transpose(3, 2, 0, 1)  # HWIO -> OIHW
            b = weights[name].get("bias", np.zeros(w.shape[0], np.float32))
            pads = [0, 0, 0, 0] if cfg["padding"] == "valid" else [w.shape[2] // 2, w.shape[3] // 2] * 2
            pending = {"w": w, "b": b, "op": "Conv", "x": x, "y": y, "name": name,
                       "attrs": dict(kernel_shape=list(w.shape[2:]), strides=list(cfg["strides"]), pads=pads)}
            x = y
            continue
        if kind == "Dense":
            pending = {"w": weights[name]["kernel"], "b": weights[name]["bias"], "op": "Gemm", "x": x, "y": y,
                       "name": name, "attrs": {}}
            x = y
            continue
        if kind == "BatchNormalization" and pending is not None:
            p = weights[name]
            scale = p["gamma"] / np.sqrt(p["moving_variance"] + cfg.get("epsilon", 1e-3))
            if pending["op"] == "Conv":
                pending["w"] = pending["w"] * scale[:, None, None, None]
            else:
                pending["w"] = pending["w"] * scale[None, :]
            pending["b"] = (pending["b"] - p["moving_mean"]) * scale + p["beta"]
            continue
        # anything else first flushes the pending Conv/Dense
        if pending is not None:
            n = pending["name"]
            nodes.append(helper.make_node(pending["op"], [pending["x"], const(f"{n}_w", pending["w"]),
                                                          const(f"{n}_b", pending["b"])], [pending["y"]],
                                          **pending["attrs"]))
            pending = None
        if kind == "Activation":
            act = cfg["activation"]
            op = {"relu": "Relu", "softmax": "Softmax", "sigmoid": "Sigmoid", "tanh": "Tanh"}[act]
            nodes.append(helper.make_node(op, [x], [y], **({"axis": 1} if op == "Softmax" else {})))
        elif kind == "MaxPooling2D":
            nodes.append(helper.make_node("MaxPool", [x], [y], kernel_shape=list(cfg["pool_size"]),
                                          strides=list(cfg["strides"] or cfg["pool_size"])))
        elif kind == "Dropout":
            continue  # no-op at inference
        elif kind == "Flatten":
            nodes.append(helper.make_node("Transpose", [x], [f"{name}_nhwc"], perm=[0, 2, 3, 1]))
            nodes.append(helper.make_node("Flatten", [f"{name}_nhwc"], [y], axis=1))
        else:
            raise SystemExit(f"layer type {kind} is not supported by this converter")
        x = y
    if pending is not None:
        n = pending["name"]
        nodes.append(helper.make_node(pending["op"], [pending["x"], const(f"{n}_w", pending["w"]),
                                                      const(f"{n}_b", pending["b"])], [pending["y"]],
                                      **pending["attrs"]))
        x = pending["y"]
    nodes.append(helper.make_node("Identity", [x], ["emotion"]))

    graph = helper.make_graph(nodes, "emotion_cnn",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, 48])],
                              [helper.make_tensor_value_info("emotion", TensorProto.FLOAT, [1, 7])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="convert_model.py")
    model.ir_version = 8
    onnx.checker.check_model(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("h5", type=Path, help="Keras model saved by the training notebook (face_model.h5)")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "emotion_cnn.onnx")
    a = p.parse_args(argv)
    out = convert(a.h5, a.out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
