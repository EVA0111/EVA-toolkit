"""EVA toolbox: the filter library's own data.

  catalog.json   curation of the plugin and vs-jetpack functions (hide with a reason, defaults, required settings,
                 input-format adapters, notes) - plain JSON, edit freely
  shims.py       runtime fixes for bugs in installed filter packages (applied before toolbox blocks run)
  recipes/*.py   blocks written in Python (BLOCK + run(clip, p, job)); _template.py shows how
  names.json     the groups and plain names the library shows
After a filter package is updated (vsjetpack, vapoursynth-*, vs-*) run the compatibility scan: blocks_scan.py."""
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, "catalog.json")
RECIPES = os.path.join(HERE, "recipes")
_CAT = {"mtime": None, "data": None}


def catalog():
    """catalog.json (re-read when it changes)"""
    try:
        m = os.path.getmtime(CATALOG)
        if _CAT["mtime"] != m:
            _CAT["data"], _CAT["mtime"] = json.load(open(CATALOG, encoding="utf-8")), m
    except Exception as e:                               # noqa: BLE001
        _CAT["data"] = {"_error": f"catalog.json: {e}"}
    d = _CAT["data"] or {}
    for k in ("hide", "defaults", "needs", "adapt", "notes"):
        d.setdefault(k, {})
    return d


# ---------------------------------------------------------------- recipes (your own blocks)
def recipes():
    """{stem: module or error text} of recipes/*.py (files starting with "_" are templates)"""
    out = {}
    if not os.path.isdir(RECIPES):
        return out
    for fn in sorted(os.listdir(RECIPES)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        stem = fn[:-3]
        try:
            spec = importlib.util.spec_from_file_location(f"eva_recipe_{stem}", os.path.join(RECIPES, fn))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not isinstance(getattr(mod, "BLOCK", None), dict) or not callable(getattr(mod, "run", None)):
                raise ValueError("needs a BLOCK dict and a run(clip, p, job) function")
            out[stem] = mod
        except Exception as e:                           # noqa: BLE001
            out[stem] = f"{type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------- groups and plain names (names.json)
NAMES = os.path.join(HERE, "names.json")
_NAMES = {"mtime": None, "data": None}


def names():
    """names.json (re-read when it changes): groups, plain names, family rules, namespace fallback"""
    try:
        m = os.path.getmtime(NAMES)
        if _NAMES["mtime"] != m:
            _NAMES["data"], _NAMES["mtime"] = json.load(open(NAMES, encoding="utf-8")), m
    except Exception:                                    # noqa: BLE001
        _NAMES["data"] = {}
    d = _NAMES["data"] or {}
    for k, v in (("groups", []), ("names", {}), ("rules", []), ("fallback", {})):
        d.setdefault(k, v)
    return d


def _human(fn):
    """function name -> words: fine_dehalo2 -> Fine dehalo2, DegrainMedian -> Degrain median"""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z][a-z])", " ", fn.replace("_", " ")).strip()
    return (s[:1].upper() + s[1:]) if s else fn


def label(call):
    """(group key, plain name) of a plugin / vs-jetpack function"""
    d = names()
    if call in d["names"]:
        g, n = d["names"][call]
        return g, n
    ns, _, fn = call.rpartition(".")
    for rx, g, tpl in d["rules"]:
        m = re.match(rx, call)
        if m:
            return g, tpl.replace("{ns}", {"mv": "MVTools", "mvu": "MVUtensils"}.get(ns, ns)).format(None, *[x[:1].upper() + x[1:] for x in m.groups()])
    return d["fallback"].get(ns, "adv"), f"{_human(fn)} ({ns})"
