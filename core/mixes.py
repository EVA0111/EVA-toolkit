"""The precision options of an AI model: which number format its layers calculate in.

TensorRT builds "strongly typed" networks: the precision of every layer is written in the ONNX file, so a mix is a rewritten file.
FP16 is fast but has only 11 bits; where that is not enough depends on the model. The layers that matter are found from the model's
structure (plan), never from layer names, so this works for any model:
  long   lengths and products summed over the whole picture (attention between channels, normalising over the picture): thousands of
         values added up in FP16 leave its range or drown the small ones
  tail   the last layers, from the last place where branches meet to the picture: what they lose is in the picture
  sums   the running sums (x + block(x)) and the first layer: every block adds its rounding to them

Measured 2026-12-22 at 640x512 on an RTX 5070 Ti, three DVD frames (fps, mean levels off full precision, worst 1 %):
  2xGTv6      FP16 24.2 / 1.866 / 13.3   Balanced 22.7 / 0.078 / 0.34   Fine 21.6 / 0.054   Extra fine 20.3 / 0.041   High 11.0 / 0.029   Exact 8.5
Tried and left out: FP32 for all attention, Softmax, Erf or LayerNormalization (no gain), for GlobalAveragePool (no gain, 5 % slower), only
the convolutions in FP16 (slower, not more exact).
The FP32 layers are set here (_islands), not with op_block_list of onnxconverter_common: that one casts only values the file
lists a type for, and most exports list none - their "kept" layers ran in FP16 all the same (found 2026-12-22; the reason 2xGTv6 was 1.9 off)."""
import json
import os
import re
import tempfile

import numpy as np

import paths

VERSION = 1                                              # of the conversion: a new one builds new engines and measures again
LONG = 1024                                              # this many values summed = over the picture, not over a window or the channels
TAIL_LAYERS = 3                                          # at most this many layers with weights count as "the last ones"

# id, name, what it is (the window's words), the engine settings
OPTIONS = [
    ("fast", "Fastest", "FP16 everywhere", {"precision": "fp16", "opt_level": 3, "fast": True}),
    ("balanced", "Balanced", "FP16, the sensitive maths in FP32", {"precision": "fp16", "mix": "balanced", "opt_level": 3, "fast": True}),
    ("fine", "Fine", "Balanced, and the last layers in FP32", {"precision": "fp16", "mix": "fine", "opt_level": 3, "fast": True}),
    ("xfine", "Extra fine", "Fine, and the running sums in FP32", {"precision": "fp16", "mix": "xfine", "opt_level": 3, "fast": True}),
    ("high", "High", "FP32, calculated the fast way (TF32)", {"precision": "fp32", "opt_level": 3, "tf32": True}),
    ("exact", "Exact", "Full FP32, the original", {"precision": "fp32", "opt_level": 3, "tf32": False}),
    ("bf16", "BF16", "Wider number range, coarser steps", {"precision": "bf16", "opt_level": 3, "fast": True}),
    ("bf16fine", "BF16 fine", "BF16, the last layers in FP32", {"precision": "bf16", "mix": "fine", "opt_level": 3, "fast": True}),
]
NAMES = {o[0]: o[1] for o in OPTIONS}
SETTINGS = {o[0]: o[3] for o in OPTIONS}
MIXES = ("balanced", "fine", "xfine")
CODE = {"balanced": "mb", "fine": "mf", "xfine": "mx"}   # in the engines' file names
GOOD_MEAN, GOOD_WORST = 0.1, 0.5                         # 8-bit levels: what "Suggested" may differ from full precision

WEIGHTS = {"Conv", "ConvTranspose", "MatMul", "Gemm", "ConvInteger"}
LAYOUT = {"Reshape", "Transpose", "Squeeze", "Unsqueeze", "Identity", "Flatten"}     # the same values, sorted differently
PLAIN = LAYOUT | {"Constant", "Cast", "Concat", "Split", "Slice", "Gather", "Pad", "Shape", "Expand"}


def tag(mix):
    """the mix in an engine's file name ('' = none)"""
    return f"{CODE[mix]}{VERSION}" if mix in CODE else ""


def option_of(eng):
    """which option these engine settings are ('' = the app decides, 'own' = set by hand)"""
    e = {k: v for k, v in (eng or {}).items() if v not in (None, "", False) or k == "tf32"}
    if e.get("args") or e.get("sparse") or (e.get("tiling") or "none") != "none":
        return "own"
    p = e.get("precision")
    if not p:
        return ""
    mix = e.get("mix") or ""
    if p == "fp16" and e.get("fast") and not mix:        # (until 2026-12-22 with optimisation level 5: the same speed and picture)
        return "fast"
    if int(e.get("opt_level", 3)) != 3:
        return "own"
    if p == "fp16":
        return mix if mix in MIXES else "fast"
    if p == "bf16":
        return "bf16fine" if mix == "fine" else "bf16" if not mix else "own"
    return "exact" if e.get("tf32") is False else "high"


# ---------------------------------------------------------------- reading a graph
class _Graph:
    """who makes and who uses every value of an ONNX graph, with the weights apart"""

    def __init__(self, m):
        self.m, self.nodes = m, list(m.graph.node)
        self.init = {i.name: i for i in m.graph.initializer}
        self.const = {o: n for n in self.nodes if n.op_type == "Constant" for o in n.output}
        self.by = {o: k for k, n in enumerate(self.nodes) for o in n.output}
        self.use = {}
        for k, n in enumerate(self.nodes):
            for x in n.input:
                self.use.setdefault(x, []).append(k)
        self.ins = {i.name for i in m.graph.input} - set(self.init)
        self.outs = {o.name for o in m.graph.output}
        # raw = the input picture, or made from it without a layer that has weights (a plain resize of the input, a mean)
        self.raw, self.fixed = set(self.ins), set(self.init) | set(self.const)
        for n in self.nodes:
            live = self.live(n)
            if not live and n.input:
                self.fixed.update(n.output)
            elif all(x in self.raw for x in live) and not self.weighted(n):
                self.raw.update(n.output)

    def live(self, n):
        """the inputs that are calculated from the picture (not weights)"""
        return [x for x in n.input if x and x not in self.fixed]

    def weighted(self, n):
        return n.op_type in WEIGHTS and any(x in self.fixed for x in n.input[:2] if x)

    def value(self, name):
        from onnx import numpy_helper
        if name in self.init:
            return numpy_helper.to_array(self.init[name])
        n = self.const.get(name)
        for a in n.attribute if n is not None else ():
            if a.name == "value":
                return numpy_helper.to_array(a.t)
        return None

    def back(self, x):
        """the value before any re-sorting"""
        while x in self.by and self.nodes[self.by[x]].op_type in LAYOUT:
            x = self.nodes[self.by[x]].input[0]
        return x


def _attrs(n):
    from onnx import helper
    return {a.name: helper.get_attribute_value(a) for a in n.attribute}


def _axes(g, n):
    a = _attrs(n).get("axes")
    if a is None and len(n.input) > 1 and n.input[1]:
        a = g.value(n.input[1])
    return None if a is None else [int(v) for v in np.asarray(a).ravel()]


def _shapes(m):
    import onnx
    try:
        m = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False, data_prop=True)
    except Exception:                                    # noqa: BLE001 - a layer onnx does not know
        pass
    out = {}
    for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if v.type.tensor_type.HasField("shape"):
            out[v.name] = [d.dim_value or None for d in v.type.tensor_type.shape.dim]
    return out


def _count(shape, axes):
    """how many values a reduction over these axes puts into one (None = depends on the picture size)"""
    if shape is None:
        return None
    n = 1
    for a in (axes if axes is not None else range(len(shape))):
        if a >= len(shape) or shape[a] is None:
            return None
        n *= shape[a]
    return n


def _long_layers(m):
    """layers that sum over the picture, by name; m: with a real picture size"""
    g, S = _Graph(m), _shapes(m)
    out, products = set(), set()
    for n in g.nodes:
        live = g.live(n)
        s = S.get(live[0]) if live else None
        c = None
        if n.op_type in ("MatMul", "Einsum") and len(live) > 1:
            products.add(n.name)
            c = s[-1] if s and n.op_type == "MatMul" else None
        elif n.op_type in ("ReduceL2", "ReduceSum", "ReduceSumSquare", "ReduceL1", "ReduceLogSumExp") and s:
            ax = _axes(g, n)
            c = _count(s, [a % len(s) for a in ax] if ax is not None else None)
        elif n.op_type == "InstanceNormalization" and s and len(s) > 2:
            c = _count(s, range(2, len(s)))
        if c and c >= LONG:
            out.add(n.name)
    # an attention that never sums over the picture (windows): its products are the sensitive part
    if not out and any(n.op_type == "Softmax" for n in g.nodes):
        out = products
    return out


def _tail_layers(m):
    """the last layers: from the last place where branches with weights meet, but at most TAIL_LAYERS layers with weights"""
    g = _Graph(m)
    need, path = {m.graph.output[0].name}, []            # path: the nodes all of the picture goes through, last one first,
    for k in range(len(g.nodes) - 1, -1, -1):            # each with the nodes of the branches between it and the one before it
        n = g.nodes[k]
        if not set(n.output) & need:
            continue
        need -= set(n.output)
        if all(o in g.raw for o in n.output):
            continue                                     # a shortcut straight from the input picture
        if not need - g.raw:
            path.append((k, []))
        elif path:
            path[-1][1].append(k)
        need |= set(g.live(n))
    tail, layers, meet = [], 0, None
    for k, branches in path:
        n = g.nodes[k]
        inner = any(g.weighted(g.nodes[j]) for j in branches)
        if layers >= TAIL_LAYERS and not inner:
            if n.op_type in LAYOUT:
                continue
            break
        tail.append(k)
        layers += g.weighted(n)
        if inner:
            meet = n
            break
        tail += branches
    names = {g.nodes[k].name for k in tail}
    for x in g.live(meet) if meet is not None else ():   # the layers that only feed the meeting place belong to it
        p = g.by.get(g.back(x))
        if p is not None and g.weighted(g.nodes[p]) and len(g.use.get(x, [])) == 1:
            names.add(g.nodes[p].name)
    return names


def _sum_layers(m):
    """the running sums x + f(x), and the first layers with weights"""
    g = _Graph(m)
    anc, out = {}, set()                                 # value -> the values it was made from, as bits
    bit = {}

    def mine(x):
        return bit.setdefault(x, 1 << len(bit))
    for n in g.nodes:
        live = g.live(n)
        a = 0
        for x in live:
            a |= anc.get(x, 0) | mine(x)
        for o in n.output:
            anc[o] = a
        if n.op_type in ("Add", "Sum") and len(live) > 1 and not all(x in g.raw for x in live):
            roots = [g.back(x) for x in live]
            if any(x != y and mine(x) & anc.get(y, 0) for x in roots for y in roots):
                out.add(n.name)
        if g.weighted(n) and live and all(x in g.raw for x in live):
            out.add(n.name)
    return out


# ---------------------------------------------------------------- rewriting
def to_fp32(m):
    """a file saved in FP16 or BF16, with the same weights in FP32"""
    from onnx import TensorProto, numpy_helper
    half = (TensorProto.FLOAT16, TensorProto.BFLOAT16)

    def up(t):
        t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))
    for t in m.graph.initializer:
        if t.data_type in half:
            up(t)
    del m.graph.value_info[:]
    for v in list(m.graph.input) + list(m.graph.output):
        if v.type.tensor_type.elem_type in half:
            v.type.tensor_type.elem_type = TensorProto.FLOAT
    for n in m.graph.node:
        for a in n.attribute:
            if a.name in ("to", "dtype") and a.i in half:
                a.i = TensorProto.FLOAT
            if a.name == "value" and a.t.data_type in half:
                up(a.t)
    ty = _types(m)                                       # its casts between FP16 and FP32 do nothing any more
    for n in m.graph.node:
        if n.op_type == "Cast" and any(a.name == "to" and a.i == TensorProto.FLOAT for a in n.attribute) and ty.get(n.input[0]) == TensorProto.FLOAT:
            n.op_type = "Identity"
            del n.attribute[:]
    return m


def saved_in(m):
    """fp32 / fp16 / bf16: what most of the weights are saved in (some files have them in Constant layers instead of the list of weights)"""
    from onnx import TensorProto
    c = {}
    for t in list(m.graph.initializer) + [a.t for n in m.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"]:
        c[t.data_type] = c.get(t.data_type, 0) + 1
    if c.get(TensorProto.BFLOAT16):
        return "bf16"
    return "fp16" if c.get(TensorProto.FLOAT16, 0) > c.get(TensorProto.FLOAT, 0) else "fp32"


def _named(m):
    """every layer gets a name of its own (they are found again by it after the constants are worked out)"""
    seen = set()
    for k, n in enumerate(m.graph.node):
        if not n.name or n.name in seen:
            n.name = f"{n.name or n.op_type}_eva{k}"
        seen.add(n.name)
    return m


def fold(m, size=None):
    """the model with everything worked out that does not depend on the picture (ONNX Runtime's basic optimisation: the same results).
    size: (w, h) = for this picture size only. A model ONNX Runtime cannot read comes back as it was."""
    import onnx
    import onnxruntime as ort
    src = onnx.ModelProto()
    src.CopyFrom(m)
    if size:
        d = src.graph.input[0].type.tensor_type.shape.dim
        for i, v in zip((0, len(d) - 2, len(d) - 1), (1, size[1], size[0])):
            d[i].dim_value = int(v)
        del src.graph.value_info[:]
        for o in src.graph.output:
            o.type.tensor_type.ClearField("shape")
    os.makedirs(paths.ENGINES, exist_ok=True)
    fd, f = tempfile.mkstemp(dir=paths.ENGINES, prefix="fold", suffix=".part")
    os.close(fd)
    try:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = f
        so.log_severity_level = 4
        ort.InferenceSession(src.SerializeToString(), so, providers=["CPUExecutionProvider"])
        r = onnx.load(f)
    except Exception:                                    # noqa: BLE001
        return src
    finally:
        try:
            os.remove(f)
        except OSError:
            pass
    if any(n.domain not in ("", "ai.onnx") for n in r.graph.node):       # layers only ONNX Runtime has
        return src
    keep = [o for o in r.opset_import if o.domain in ("", "ai.onnx")]
    del r.opset_import[:]
    r.opset_import.extend(keep)
    return _named(r)


def shuffled_up(m):
    """ConvTranspose -> Conv + DepthToSpace: the same sums, sorted differently. TensorRT has no BF16 ConvTranspose and refuses an FP32 one
    in an FP16 network. Only where the picture grows exactly by the stride; others stay."""
    from onnx import helper, numpy_helper
    g, new, k = _Graph(m), [], 0
    for n in g.nodes:
        w = g.value(n.input[1]) if n.op_type == "ConvTranspose" else None
        at = _attrs(n) if w is not None else {}
        ok = w is not None and w.ndim == 4 and at.get("auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET") and not at.get("output_shape") \
            and (len(n.input) < 3 or not n.input[2] or g.value(n.input[2]) is not None)
        if ok:
            s, p, op = at.get("strides", [1, 1]), at.get("pads", [0] * 4), at.get("output_padding", [0, 0])
            K = w.shape[2:]
            ok = s[0] == s[1] and p[0] == p[2] and p[1] == p[3] and list(at.get("dilations", [1, 1])) == [1, 1] and \
                all(K[i] + op[i] == s[i] + 2 * p[i] for i in (0, 1))
        if not ok:
            new.append(n)
            continue
        k += 1
        s, grp, (ci, cg) = s[0], at.get("group", 1), w.shape[:2]          # cg: output channels of one group
        r = max(max(-(-(K[i] - 1 - p[i]) // s), -(-(s - 1 + p[i]) // s)) for i in (0, 1))      # reach of the new kernel
        v = np.zeros((cg * grp * s * s, ci // grp, 2 * r + 1, 2 * r + 1), w.dtype)
        for a in range(s):
            for b in range(s):
                for oy in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        y, x = a + p[0] - oy * s, b + p[1] - ox * s
                        if 0 <= y < K[0] and 0 <= x < K[1]:
                            for j in range(grp):         # w: (inputs, outputs of a group)
                                part = w[j * ci // grp:(j + 1) * ci // grp, :, y, x].T
                                v[j * cg * s * s + a * s + b:(j + 1) * cg * s * s:s * s, :, oy + r, ox + r] = part
        t = f"_eva_up{k}"
        m.graph.initializer.append(numpy_helper.from_array(v, "w" + t))
        inp = [n.input[0], "w" + t]
        if len(n.input) > 2 and n.input[2]:
            m.graph.initializer.append(numpy_helper.from_array(np.repeat(g.value(n.input[2]), s * s), "b" + t))
            inp.append("b" + t)
        mid = n.output[0] if s == 1 else "c" + t
        new.append(helper.make_node("Conv", inp, [mid], pads=[r] * 4, group=grp, kernel_shape=[2 * r + 1] * 2, name=n.name))
        if s > 1:
            new.append(helper.make_node("DepthToSpace", [mid], [n.output[0]], blocksize=s, mode="CRD", name=n.name + "_eva_shuffle"))
    del m.graph.node[:]
    m.graph.node.extend(new)
    used = {x for n in new for x in n.input} | {o.name for o in m.graph.output}
    keep = [i for i in m.graph.initializer if i.name in used]
    if len(keep) < len(m.graph.initializer):
        del m.graph.initializer[:]
        m.graph.initializer.extend(keep)
    return m


def limits(m):
    """Clip with one limit -> Max / Min. TensorRT's BF16 Clip is wrong when the other limit is missing: a lower limit gave 0 (a division by
    it: not a number), an upper one was 2.0 off where 0.004 is normal. With both limits it is right and stays."""
    from onnx import helper, numpy_helper
    g, new = _Graph(m), []
    for n in m.graph.node:
        lim = dict(zip(("min", "max"), n.input[1:])) if n.op_type == "Clip" else {}
        for a in n.attribute if n.op_type == "Clip" else ():       # (files older than opset 11 have the limits here)
            lim[a.name] = f"{n.output[0]}_eva_{a.name}"
            g.init[lim[a.name]] = numpy_helper.from_array(np.array(a.f, np.float32), lim[a.name])
        real = {}
        for k, x in lim.items():
            v = g.value(x) if x else None
            if x and not (v is not None and np.all(np.abs(v) > 3e38)):       # (the largest number there is = no limit)
                real[k] = x
        if n.op_type != "Clip" or len(real) != 1:
            new.append(n)
            continue
        k, x = next(iter(real.items()))
        if x not in g.fixed and x not in g.by:
            m.graph.initializer.append(g.init[x])
        new.append(helper.make_node("Max" if k == "min" else "Min", [n.input[0], x], [n.output[0]], name=n.name))
    del m.graph.node[:]
    m.graph.node.extend(new)
    return m


def _types(m):
    import onnx
    try:
        m = onnx.shape_inference.infer_shapes(m, check_type=False, strict_mode=False, data_prop=False)
    except Exception:                                    # noqa: BLE001
        pass
    ty = {v.name: v.type.tensor_type.elem_type for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    ty.update({i.name: i.data_type for i in m.graph.initializer})
    return ty


def _islands(m, keep):
    """the nodes named in keep calculate in FP32 inside the FP16 network: a Cast before and after each, their weights in FP32"""
    from onnx import TensorProto, helper, numpy_helper
    ty, init, uses, nodes = _types(m), {i.name: i for i in m.graph.initializer}, {}, []
    for n in m.graph.node:
        for x in n.input:
            uses[x] = uses.get(x, 0) + 1
    half = lambda x: ty.get(x, TensorProto.FLOAT16) == TensorProto.FLOAT16      # (sizes and conditions stay as they are)
    for k, n in enumerate(m.graph.node):
        if n.name not in keep or n.op_type in PLAIN or not any(o and half(o) for o in n.output):
            nodes.append(n)
            continue
        for i, x in enumerate(list(n.input)):
            if not x or not half(x):
                continue
            if x in init:
                a = numpy_helper.to_array(init[x]).astype(np.float32)
                if uses[x] > 1:
                    n.input[i] = f"{x}_eva32_{k}"
                    m.graph.initializer.append(numpy_helper.from_array(a, n.input[i]))
                else:
                    init[x].CopyFrom(numpy_helper.from_array(a, x))
                continue
            n.input[i] = f"{x}_eva32_{k}_{i}"
            nodes.append(helper.make_node("Cast", [x], [n.input[i]], to=TensorProto.FLOAT, name=n.input[i] + "_cast"))
        nodes.append(n)
        for i, o in enumerate(list(n.output)):
            if o and half(o):
                n.output[i] = f"{o}_eva32"
                nodes.append(helper.make_node("Cast", [n.output[i]], [o], to=TensorProto.FLOAT16, name=n.output[i] + "_back"))
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    return m


def _only32(m):
    """inputs that may never be FP16: the factors of a Resize, the numbers of a Range (the conversion makes every constant FP16)"""
    from onnx import TensorProto, helper, numpy_helper
    init, new = {i.name: i for i in m.graph.initializer}, []
    for k, n in enumerate(m.graph.node):
        for i, x in enumerate(list(n.input)):
            if not x or not (n.op_type == "Resize" and i == 2 or n.op_type == "Upsample" and i == 1 or n.op_type == "Range"):
                continue
            if x in init:
                if init[x].data_type != TensorProto.FLOAT16:
                    continue
                n.input[i] = f"{x}_eva32_{k}"
                m.graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(init[x]).astype(np.float32), n.input[i]))
            elif n.op_type != "Range" or _types(m).get(x) == TensorProto.FLOAT16:
                n.input[i] = f"{x}_eva32_{k}"
                new.append(helper.make_node("Cast", [x], [n.input[i]], to=TensorProto.FLOAT, name=n.input[i] + "_cast"))
        new.append(n)
        if n.op_type == "Range" and _types(m).get(n.output[0]) == TensorProto.FLOAT16:
            o = n.output[0]
            n.output[0] = o + "_eva32"
            new.append(helper.make_node("Cast", [n.output[0]], [o], to=TensorProto.FLOAT16, name=o + "_eva32_back"))
    del m.graph.node[:]
    m.graph.node.extend(new)
    return m


def _direct(m):
    """FP32 -> FP16 -> FP32 between two FP32 layers: the FP32 value is handed over as it is, also through a Reshape / Transpose.
    Without this the FP32 of neighbouring layers is lost on the way."""
    from onnx import TensorProto
    to = lambda n: next((a.i for a in n.attribute if a.name == "to"), None)
    for _ in range(8):
        by = {o: n for n in m.graph.node for o in n.output}
        use = {}
        for n in m.graph.node:
            for x in n.input:
                use.setdefault(x, []).append(n)
        outs, done = {o.name for o in m.graph.output}, 0
        for n in m.graph.node:
            if n.op_type != "Cast" or to(n) != TensorProto.FLOAT:
                continue
            p = by.get(n.input[0])
            if p is None:
                continue
            if p.op_type == "Cast" and to(p) == TensorProto.FLOAT16:
                n.input[0] = p.input[0]
                done += 1
            elif p.op_type in LAYOUT:                    # sorted differently in between: that happens in FP32 too
                q = by.get(p.input[0])
                all32 = all(u.op_type == "Cast" and to(u) == TensorProto.FLOAT for u in use.get(p.output[0], [])) and p.output[0] not in outs
                if q is not None and q.op_type == "Cast" and to(q) == TensorProto.FLOAT16 and all32:
                    p.input[0] = q.input[0]
                    done += 1
        used = {x for n in m.graph.node for x in n.input} | outs
        keep = [n for n in m.graph.node if any(o in used for o in n.output)]
        if len(keep) == len(m.graph.node) and not done:
            break
        del m.graph.node[:]
        m.graph.node.extend(keep)
    return m


def _nominal(m):
    """the picture size the structure is looked at: the model's own, else a DVD's"""
    d = [x.dim_value for x in m.graph.input[0].type.tensor_type.shape.dim]
    return None if len(d) < 4 or (d[-1] and d[-2]) else (640, 512)


def plan(m, size=None):
    """(the model ready for the conversion, {"long", "tail", "sums": layer names}). size: (w, h) = for this picture size only, which also
    settles what a model decides from the size (If); None = for every size"""
    m = _named(m)
    base = fold(m, size)
    look = None if size else _nominal(m)
    long = _long_layers(fold(m, look) if look else base)
    base = limits(shuffled_up(base))
    tail = _tail_layers(base)
    return base, {"long": long, "tail": tail, "sums": _sum_layers(base) - tail}


def convert(m, prec, mix="", size=None):
    """an FP32 / FP16 / BF16 model -> (the network of one option, its plan). prec fp16 / bf16, mix '' / balanced / fine / xfine,
    size: see plan"""
    from onnxconverter_common import float16
    import aiupscale as A
    m, P = plan(to_fp32(m), size)
    keep = set(P["long"]) if mix else set()
    if mix in ("fine", "xfine"):
        keep |= P["tail"]
    if mix == "xfine":
        keep |= P["sums"]
    keep |= {n + "_eva_shuffle" for n in keep}
    m = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True, op_block_list=[])
    m = _only32(A._fix_mixed_types(A._fix_clip_types(m)))
    if keep:
        m = _direct(_islands(m, keep))
    return (A._to_bf16(m) if prec == "bf16" else m), P


# ---------------------------------------------------------------- which options a model has
def _kept_file(sha):
    return os.path.join(paths.ENGINES, "check", f"{sha}.mix.json")


def has(path, sha):
    """what is known about a model's layers: {"long", "tail", "sums": how many}; read once per file, then kept"""
    f = _kept_file(sha)
    try:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("v") == VERSION:
            return d
    except (OSError, ValueError):
        pass
    import onnx
    return keep_has(sha, plan(to_fp32(onnx.load(path)))[1])


def keep_has(sha, P):
    d = {"v": VERSION, **{k: len(v) for k, v in P.items()}}
    try:
        os.makedirs(os.path.dirname(_kept_file(sha)), exist_ok=True)
        with open(_kept_file(sha), "w", encoding="utf-8") as fh:
            json.dump(d, fh)
    except OSError:
        pass
    return d


def fitting(known):
    """the options that make a difference for a model (known = has(); None = its layers are not known yet)"""
    out = [o[0] for o in OPTIONS]
    if not known or not known.get("long"):
        out.remove("balanced")
    if known and not known.get("tail"):
        out = [o for o in out if o not in ("fine", "bf16fine")]
    if known and not known.get("sums"):
        out.remove("xfine")
    return out


def words(oid, known):
    """what an option is, in the window's words (a model without sensitive maths has no Balanced to build on)"""
    w = next(o[2] for o in OPTIONS if o[0] == oid)
    return "FP16, the last layers in FP32" if oid == "fine" and not (known or {}).get("long") else w


def rate(rows):
    """rows [{id, fps, mean, worst, ...}] -> (the suggested id, {ids that another option beats in speed and exactness})"""
    ok = [r for r in rows if r.get("fps") and r.get("mean") is not None]
    good = [r for r in ok if r["mean"] <= GOOD_MEAN and r["worst"] <= GOOD_WORST]
    best = max(good, key=lambda r: r["fps"])["id"] if good else None
    weak = {r["id"] for r in ok if any(q["fps"] >= r["fps"] and q["mean"] <= r["mean"] and (q["fps"], -q["mean"]) != (r["fps"], -r["mean"]) for q in ok)}
    return best, weak - {best, "exact"}
