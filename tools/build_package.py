"""Builds the `eva` Python package (a wheel) from core\\ and models\\: the same engine as the app, for VapourSynth scripts
anywhere. Nothing is uploaded.
    python tools\\build_package.py [out folder]        (default: temp\\evapkg)
The engine's modules are plain names inside the app (paths, lut, runner ...). In the package they live in eva._core and
every import of one is rewritten to it, so they can never clash with a script's own files or other packages."""
import ast
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
CORE, MODELS = os.path.join(SRC, "core"), os.path.join(SRC, "models")
APP_ONLY = {"server", "vsview_live", "scopes", "dvdrestore_vk"}          # the window's side of the engine
MODEL_CODE = ["repairnet_core"]
WEIGHTS = ["aanet", "blocknet", "chromanet", "clipnet", "combnet", "dotnet", "dvdnet_precise", "dvdnet_temporal", "halonet", "repairnet", "repairnet_v1", "blocknet_v2"]
OPTIONAL = {"torch", "torchvision", "triton-windows", "tensorrt_cu13", "tensorrt_cu13_bindings", "tensorrt_cu13_libs", "onnx",
            "cuda-bindings", "cuda-pathfinder", "onnxconverter-common", "spandrel", "onnxruntime-directml"}
LEAVE = {"vapoursynth-mlrt-ort", "vapoursynth-mlrt-trt"}               # only the Filter library offers them; R81 refuses the first


def rewrite(text, names, where):
    """imports of the engine's own modules -> eva._core"""
    lines = text.split("\n")
    edits = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in names for a in node.names):
            if node.lineno != node.end_lineno:
                raise SystemExit(f"{where}:{node.lineno}: import over several lines")
            new = "; ".join(f"from eva._core import {a.name}" + (f" as {a.asname}" if a.asname else "") if a.name in names else
                            f"import {a.name}" + (f" as {a.asname}" if a.asname else "") for a in node.names)
            if any("." in a.name and a.name.split(".")[0] in names for a in node.names):
                raise SystemExit(f"{where}:{node.lineno}: dotted import of an engine module")
            edits.append((node.lineno - 1, node.col_offset, node.end_col_offset, new))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module.split(".")[0] in names:
            a = node.col_offset
            m = re.match(rb"from\s+", lines[node.lineno - 1].encode()[a:])
            edits.append((node.lineno - 1, a, a + m.end(), "from eva._core."))
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__" and node.args and \
                isinstance(node.args[0], ast.Constant) and node.args[0].value in names:
            n = node.args[0].value
            edits.append((node.lineno - 1, node.col_offset, node.end_col_offset, f'__import__("eva._core.{n}", fromlist=["{n}"])'))
    for i, a, b, new in sorted(edits, reverse=True):       # (columns are utf-8 bytes)
        raw = lines[i].encode()
        lines[i] = (raw[:a] + new.encode() + raw[b:]).decode()
    out = "\n".join(lines)
    ast.parse(out)
    return out, len(edits)


def requirements():
    need, gpu = [], []
    for ln in open(os.path.join(CORE, "requirements.txt"), encoding="utf-8"):
        ln = ln.split("#")[0].strip()
        m = re.match(r"([\w.-]+)==([\w.+]+)$", ln)
        if m:
            n, v = m.group(1), m.group(2).split("+")[0]
            top = "" if n.lower() == "pillow" else f",<{int(v.split('.')[0]) + 1}"     # the major version EVA is tested with, not a newer one
            (gpu if n in OPTIONAL else need).append(f"{n}>={v}{top}")
    keep = lambda r: r.lower().startswith(("vapoursynth", "numpy", "scipy", "pillow", "vs_temporalfix", "vsjetpack", "einops"))
    return [r for r in need if keep(r) and r.split(">=")[0] not in LEAVE], gpu


def main():
    out = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(SRC, "temp", "evapkg")
    stage, dist = os.path.join(out, "src"), os.path.join(out, "dist")
    shutil.rmtree(stage, ignore_errors=True)
    pkg = os.path.join(stage, "eva")
    os.makedirs(os.path.join(pkg, "_core")); os.makedirs(os.path.join(pkg, "models")); os.makedirs(dist, exist_ok=True)
    mods = {f[:-3]: os.path.join(CORE, f) for f in os.listdir(CORE) if f.endswith(".py") and f[:-3] not in APP_ONLY}
    mods.update({m: os.path.join(MODELS, m + ".py") for m in MODEL_CODE})
    names = set(mods) | {"eva_toolbox"}
    n = 0
    for m, p in mods.items():
        t, k = rewrite(open(p, encoding="utf-8-sig").read(), names, p)
        n += k
        open(os.path.join(pkg, "_core", m + ".py"), "w", encoding="utf-8", newline="\n").write(t)
    for root, dirs, files in os.walk(os.path.join(CORE, "eva_toolbox")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        to = os.path.join(pkg, "_core", "eva_toolbox", os.path.relpath(root, os.path.join(CORE, "eva_toolbox")))
        os.makedirs(to, exist_ok=True)
        for f in files:
            if f.endswith(".py"):
                t, k = rewrite(open(os.path.join(root, f), encoding="utf-8-sig").read(), names, os.path.join(root, f))
                open(os.path.join(to, f), "w", encoding="utf-8", newline="\n").write(t)
            else:
                shutil.copyfile(os.path.join(root, f), os.path.join(to, f))
    open(os.path.join(pkg, "_core", "__init__.py"), "w").write('"""EVA toolkit\'s engine (private: use the functions of `eva`, or eva.engine)."""\n')
    shutil.copyfile(os.path.join(CORE, "eva", "__init__.py"), os.path.join(pkg, "__init__.py"))
    for w in WEIGHTS:
        shutil.copyfile(os.path.join(MODELS, w + ".pt"), os.path.join(pkg, "models", w + ".pt"))
    shutil.copytree(os.path.join(MODELS, "grain"), os.path.join(pkg, "models", "grain"))
    shutil.copyfile(os.path.join(SRC, "LICENSE"), os.path.join(stage, "LICENSE"))
    ver = re.search(r'__version__ = "([^"]+)"', open(os.path.join(CORE, "eva", "__init__.py"), encoding="utf-8").read()).group(1)
    need, gpu = requirements()
    q = lambda r: "[" + ", ".join(f'"{x}"' for x in r) + "]"
    open(os.path.join(stage, "README.md"), "w", encoding="utf-8").write(ast.get_docstring(ast.parse(open(os.path.join(CORE, "eva", "__init__.py"), encoding="utf-8").read())) + "\n")
    open(os.path.join(stage, "pyproject.toml"), "w", encoding="utf-8").write(f'''[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "eva-toolkit"
version = "{ver}"
description = "DVD, laserdisc and tape restoration for VapourSynth: IVTC, halos, dot crawl, MPEG damage, colour bleed, stabilizing"
readme = "README.md"
requires-python = ">=3.12"
license = {{file = "LICENSE"}}
dependencies = {q(need)}

[project.optional-dependencies]
nvidia = {q(gpu)}
torch = {q([g for g in gpu if g.startswith("torch>")])}

[tool.setuptools]
packages = ["eva", "eva._core", "eva._core.eva_toolbox", "eva.models"]
include-package-data = false

[tool.setuptools.package-data]
"eva.models" = ["*.pt", "grain/*.pth"]
"eva._core.eva_toolbox" = ["**/*"]
''')
    open(os.path.join(pkg, "models", "__init__.py"), "w").close()
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", stage, "--no-deps", "--no-build-isolation", "-w", dist, "-q"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout[-3000:] + r.stderr[-3000:])
    whl = os.path.join(dist, f"eva_toolkit-{ver}-py3-none-any.whl")
    print(f"{whl}  {os.path.getsize(whl) / 1e6:.0f} MB, {len(mods)} modules, {n} imports rewritten", flush=True)


if __name__ == "__main__":
    main()
