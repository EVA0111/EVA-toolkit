// The Add window (Repair > + Add): two tabs, Filters and Models, one search box. Rows with a single + Add button; the details
// (what it does, its settings, the code it adds) open inside the row. Filters: Suggested for the place they go, Favorites, Recent
// and 8 task categories. Everything addable: the app's stages that can run as an extra step, code templates, VapourSynth plugins,
// vs-jetpack, your AI models (modellib.js) and your own filters (VSF_LIB).
// VSFB (app.js) holds the target group and an optional onAdd callback.
"use strict";

const PICK = { items: [], cats: [], cat: "all", chip: "all", sel: null, showUntested: false, added: 0, host: null,
               eng: {}, engOpen: {}, building: null, src: {} };     // eng: model path -> the engine settings chosen in the library (used when the model is added)
// app stages that make sense as an extra step anywhere (the ones every chain has - source, IVTC, output, the grade,
// crop / size - stay in their Guided panels)
const PICK_EVA_OK = new Set(["deblend_ai", "aa", "cleanup", "xtalk", "deblock", "halos", "chroma", "neutral", "stab", "still_lock",
                             "sharpen", "lines", "format", "jet_qtgmc", "jet_dfttest", "jet_aa"]);
const PICK_TEMPLATES = [
  { name: "AviSynth code", desc: "Run AviSynth code on the picture (`last`). Needs AviSynth+ 64-bit installed (its own plugins work too); more plugins (.dll, 64-bit) and functions (.avsi) go in my_filters\\avisynth. The picture is 8-bit by default (most AviSynth plugins need that); add 'keep bit depth' to the first line to keep 10/16-bit. A script that deinterlaces or does the IVTC itself (TDeint, QTGMC, TFM, SRestore): turn on 'do the IVTC myself' in this group, so it gets the raw interlaced picture.",
    code: "# AviSynth script - `last` is the picture of the chain; end with `return clip` or just let the last line be the result.\n# Deinterlacing / IVTC in this script: switch 'do the IVTC myself' on for this group (the script then gets the raw interlaced picture).\n# Plugins (.dll) and functions (.avsi) in my_filters\\avisynth load by themselves. The picture is 8-bit; write `# AviSynth script - keep bit depth` above to keep 10/16-bit.\nsrc = last\nwork = src.Blur(0.5)\nreturn work" },
  { name: "Mask merge (two ways through a mask)", desc: "Strong denoise in flat areas, the original lines kept - a branch and a mask in a few lines.",
    code: "import vstools, vsmasktools\nstrong = core.zsmooth.FluxSmoothST(clip, temporal_threshold=12, spatial_threshold=12)   # way 1: strong\nmask = vsmasktools.Kirsch.edgemask(vstools.get_y(clip)).std.Maximum()   # the outlines\nclip = core.std.MaskedMerge(strong, clip, mask, first_plane=True)" },
  { name: "Only some frames (a frame range)", desc: "A filter on source frames A to B only (as numbered on the Timeline).",
    code: "alt = core.std.BoxBlur(clip, hradius=2, vradius=2)            # your filter here\nclip = dr.splice_src(clip, alt, [(1000, 1500)])" },
  { name: "Tile an AI model", desc: "Split the picture into tiles for a model with a size or VRAM limit, then put it back together (vs_tiletools).",
    code: "import vs_tiletools\nclip = vs_tiletools.tile(clip, width=256, height=256, overlap=16)\n# clip = ... your model on the tiles ...\nclip = vs_tiletools.untile(clip, fade=True)" },
];
const PICK_ICON = { eva: ["◆", "#5b6cf0"], tpl: ["{ }", "#7a6a2c"], ai: ["✦", "#b4566a"], my: ["★", "#b4566a"], den: ["≈", "#2f8f86"], deb: ["▤", "#7a6a2c"],
  dbk: ["▦", "#6d6a9e"], ana: ["◍", "#a0773a"], dhl: ["◌", "#2f8f86"], shp: ["◆", "#a0773a"], aa: ["⟋", "#3b6b9e"], ivtc: ["≡", "#3b5378"],
  mo: ["↝", "#3b6b9e"], blur: ["◐", "#555e74"], rs: ["⤢", "#555e74"], col: ["◑", "#a05a8a"], geo: ["⛶", "#555e74"], frm: ["⧗", "#555e74"],
  mask: ["◧", "#8a5fbf"], meas: ["▥", "#555e74"], txt: ["T", "#555e74"], adv: ["ƒ", "#555e74"], dist: ["∿", "#b4566a"], tile: ["▦", "#7a6a2c"] };
function pickStore(k, d) { try { return JSON.parse(localStorage.getItem(k) || "null") || d; } catch { return d; } }
function pickSave(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* no storage */ } }
function pickId(f) { return f.pickId || `${f.kind}:${f.call || ""}:${f.path || f.id || ""}`; }
function pickSrc(f) {
  return { eva: "EVA stage", tpl: "Code template", ai: f.fmts || (f.path ? (f.path.split(".").pop() || "").toUpperCase() : "AI model"), my: "Your filter", node: "Your custom filter", code: "Python", jet: "vs-jetpack" }[f.kind]
    || "Plugin · " + (f.call || "").split(".")[0];
}
// the file of a model entry that is used: the one picked in its Source section, else what Automatic chooses for this video
function aiResolve(f) {
  if (f.kind !== "ai" || !f.variants) return f;
  const w = S.info ? S.info.width : 0, h = S.info ? S.info.height : 0;
  const v = (PICK.src[f.pickId] && f.variants.find((x) => x.path === PICK.src[f.pickId])) || aiAuto(f, w, h);
  return { ...f, path: v.path, file: v.file, mb: v.mb, defaults: { ...(f.defaults || {}), model: v.path } };
}
function pickDesc(f) { return (f.doc || f.note || "").trim() || (["eva", "tpl"].includes(f.kind) ? "" : vsfCatInfo(f.group)[1]); }
function pickText(f) { return `${f.name} ${f.call || ""} ${pickDesc(f)} ${(f.args || []).map((a) => a.name).join(" ")}`; }
function pickTraits(f) {                              // badges: GPU, temporal, slow, needs setup
  const t = pickText(f).toLowerCase(), c = (f.call || "").toLowerCase();
  const gpu = f.kind === "ai" || /cuda|tensorrt|\btrt\b|nvidia|dlvfx|undistort|bm3dcuda|vsmlrt|\bai\b|net\)/.test(t)
    || (f.kind === "eva" && /ai|net/i.test(`${f.name} ${f.doc}`));
  const temporal = f.group === "mo" || /temporal|degrain|tmedian|ttemp|stabil|still|undistort|overlaps|\btr\b|tr0|thsad|radius.*frames|cleanup/.test(t)
    || (f.args || []).some((a) => /^(tr|tr\d|tradius|temporal_radius|temp_window|delta|frames)$/.test(a.name));
  const slow = /eedi3|bm3d|undistort|qtgmc|nlmeans|knlm|dfttest|fsr|sangnom|\bai\b/.test(t) || f.kind === "ai";
  return { gpu, temporal, slow, setup: f.status === "args" };
}
function pickBuild() {
  if (PICK.only === "ai") {                             // + Add a model: only your AI models (the folders / files they come from are set at the top)
    PICK.items = (VSF_LIB || []).filter((f) => f.kind === "ai").map((f) => ({ ...f, pickId: pickId(f) }));
    const g = (VSF_GROUPS || []).find((x) => x[0] === "ai");
    PICK.cats = [{ key: "ai", name: "Your AI models", desc: g ? g[2] : "", sec: "Models" }];
    return;
  }
  const items = [];
  for (const T of (CHM.lib && CHM.lib.blocks) || []) {
    if (!PICK_EVA_OK.has(T.id)) continue;
    if (S.info && T.ntsc === true && S.info.pal) continue;
    if (S.info && T.ntsc === false && !S.info.pal) continue;
    items.push({ kind: "eva", id: T.id, pickId: "eva:" + T.id, name: T.name, group: "eva", doc: T.desc, status: "ok", block: T });
  }
  for (const t of PICK_TEMPLATES) items.push({ kind: "tpl", pickId: "tpl:" + t.name, name: t.name, group: "tpl", doc: t.desc, code: t.code, status: "ok" });
  PICK.items = [...items, ...(VSF_LIB || []).filter((f) => f.kind !== "ai").map((f) => ({ ...f, pickId: pickId(f) }))];   // AI models: + Add a model
  PICK.cats = [{ key: "eva", name: "EVA stages", desc: "The app's own repair steps, as an extra step anywhere", sec: "EVA toolkit" },
               { key: "tpl", name: "Code templates", desc: "Ready-made code: mask merge, a frame range, tiling", sec: "EVA toolkit" },
               ...(VSF_GROUPS || []).filter(([key]) => key !== "ai").map(([key, name, desc]) => ({ key, name, desc, sec: "Filters" }))];
}
function pickWords() { return $("vsfDlgSearch").value.toLowerCase().split(/\s+/).filter(Boolean); }
function pickMatch(f, words) {
  if (!words.length) return true;
  const ci = vsfCatInfo(f.group), tk = PICK_TASKS.find((x) => x.key === pickTask(f));
  const tx = `${pickText(f)} ${ci[0]} ${ci[1]} ${tk ? tk.name : ""} ${pickSrc(f)}`.toLowerCase();
  return words.every((w) => tx.includes(w));
}
function pickUsable(f) { return PICK.showUntested || !f.status || f.status === "ok" || f.status === "args" || f.kind === "my"; }
// ---- tasks: the categories people think in (the 20 technical groups of the plugin library fold into 8)
const PICK_TASKS = [
  { key: "clean", name: "Clean noise and artifacts", groups: ["den", "deb", "dbk", "ana"] },
  { key: "halos", name: "Fix halos and edges", groups: ["dhl", "aa"] },
  { key: "ivtc", name: "Deinterlace, IVTC and frames", groups: ["ivtc", "mo", "frm"] },
  { key: "sharp", name: "Sharpen and blur", groups: ["shp", "blur"] },
  { key: "colour", name: "Colour and levels", groups: ["col"] },
  { key: "size", name: "Size, crop and shape", groups: ["rs", "geo", "dist"] },
  { key: "tools", name: "Masks and tools", groups: ["mask", "meas", "txt", "tile", "adv"] },
  { key: "own", name: "Your own", groups: ["my"] },
];
const PICK_EVA_TASK = { deblend_ai: "clean", aa: "halos", cleanup: "clean", xtalk: "colour", deblock: "clean", halos: "halos", chroma: "colour", neutral: "colour",
  stab: "clean", still_lock: "clean", sharpen: "sharp", lines: "sharp", format: "tools", jet_qtgmc: "ivtc", jet_dfttest: "clean", jet_aa: "halos" };
// where the filter will go (the step it follows) -> the tasks worth suggesting there
const PICK_SPOT = { "": ["ivtc"], telecine: ["ivtc"], composite: ["clean"], compression: ["clean", "halos"], halos: ["halos", "clean"], colour: ["clean", "halos", "colour"],
  stab: ["clean"], crop: ["size"], size: ["size", "sharp"], sharpen: ["sharp"] };
function pickTask(f) {
  if (f.kind === "eva") return PICK_EVA_TASK[f.id] || "tools";
  if (f.kind === "tpl") return "tools";
  const t = PICK_TASKS.find((x) => x.groups.includes(f.group));
  return t ? t.key : "tools";
}
function pickSuggest(items) {
  const g = VSFB.g, after = g ? vsfAfter(g) : "colour", tasks = PICK_SPOT[after] || ["clean", "halos"], rec = pickStore("pickRecent", []);
  const rank = (f) => tasks.indexOf(pickTask(f)) * 10 + (f.kind === "eva" ? 0 : f.kind === "jet" ? 3 : 6) + (rec.includes(f.pickId) ? -5 : 0);
  const fit = (f) => f.kind === "eva" || ["den", "dhl", "dbk", "deb", "aa", "ivtc", "shp", "ana", "mo", "rs"].includes(f.group);   // not the helper functions (planes, bit depth, limiters)
  return items.filter((f) => f.status === "ok" && f.kind !== "code" && f.kind !== "node" && fit(f) && tasks.includes(pickTask(f)))
    .sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name)).slice(0, 8);
}
function pickChips(f) {                                // one source chip, plus GPU / needs setup
  const tr = pickTraits(f), out = [];
  const src = { eva: "EVA", tpl: "Code", my: "Yours", node: "Yours", code: "Code", jet: "vs-jetpack", ai: "AI" }[f.kind] || "Plugin";
  out.push(["bd src", src, pickSrc(f)]);
  if (tr.gpu) out.push(["bd gpu", "GPU", "Runs on the graphics card"]);
  if (tr.setup) out.push(["bd warn", "Needs setup", "You fill in some settings after adding it"]);
  else if (f.status && f.status !== "ok" && f.kind !== "my") out.push(["bd dim", "untested", "Not checked on this computer"]);
  return out;
}
function pickFoot(n) {
  const c = $("pickCount"); if (!c) return;
  c.textContent = PICK.added && !VSFB.replace ? `${PICK.added} added` : `${n} shown`;
}
// one row: name + one line, chips, details (▸) and the Add button. Details open inside the row (PICK.host)
function pickRow(f, fav, kind) {
  const open = PICK.sel && PICK.sel.pickId === f.pickId;
  const wrap = el("div", "pk-item" + (open ? " open" : ""));
  const r = el("div", "pk-row" + (kind === "my" ? " pk-special" : "")); r._f = f; r.dataset.id = f.pickId;
  const star = el("button", "pk-star" + (fav.includes(f.pickId) ? " on" : ""), fav.includes(f.pickId) ? "★" : "☆"); star.title = "Favorite";
  star.onclick = (e) => { e.stopPropagation(); const v = pickStore("pickFav", []); pickSave("pickFav", v.includes(f.pickId) ? v.filter((x) => x !== f.pickId) : [...v, f.pickId]); pickRender(); };
  const t = el("div", "pk-t"), d = pickDesc(f);
  t.append(el("b", null, f.name || f.call), el("span", "pk-d", kind === "my" ? "A few lines of your own VapourSynth or AviSynth code" : d || " "));
  if (d) t.title = d;
  const chips = el("div", "pk-chips"); for (const [c, tx, tip] of pickChips(f)) { const s = el("span", c, tx); s.title = tip; chips.appendChild(s); }
  const more = el("button", "pk-more", open ? "▾" : "▸"); more.title = "Details and settings";
  const add = el("button", "pk-add", kind === "my" ? "Open editor" : VSFB.replace ? "Use this" : "+ Add");
  add.onclick = (e) => { e.stopPropagation(); pickAddRow(f, add); };
  if (kind === "my") { r.append(t, add); r.onclick = () => add.click(); }          // the "write my own" row: one click opens the editor
  else { r.append(star, t, chips, more, add); r.onclick = () => pickToggle(f, wrap, more); }
  wrap.appendChild(r);
  if (open) { const h = el("div", "pk-x"); wrap.appendChild(h); PICK.host = h; }
  return wrap;
}
function pickAddRow(f, btn) {                          // + Add: adds, and the window stays open for the next one
  pickAdd(f);
  if (f.kind === "code" && btn.textContent === "Open editor") return;
  if (!VSFB.replace) { PICK.added++; pickFoot(0); const c = $("pickCount"); if (c) c.textContent = `${PICK.added} added`; }
  const old = btn.textContent; btn.textContent = "Added ✓"; btn.classList.add("done");
  setTimeout(() => { btn.textContent = old; btn.classList.remove("done"); }, 1300);
}
function pickToggle(f, wrap, more) {                   // open / close the details of one row without redrawing the list
  const was = PICK.sel && PICK.sel.pickId === f.pickId;
  for (const o of $$("#vsfDlgRows .pk-item.open")) { o.classList.remove("open"); const x = o.querySelector(".pk-x"); if (x) x.remove(); const m = o.querySelector(".pk-more"); if (m) m.textContent = "▸"; }
  PICK.host = null; PICK.sel = null; VSFB.sel = null;
  if (!was) {
    PICK.sel = f; VSFB.sel = f; wrap.classList.add("open"); more.textContent = "▾";
    const h = el("div", "pk-x"); wrap.appendChild(h); PICK.host = h; pickSide();
  }
}
function pickRender() {
  if (PICK.only === "ai") return mlRender();
  VSFB.cat = PICK.cat === "own" ? "my" : PICK.cat;
  const words = pickWords(), fav = pickStore("pickFav", []), recent = pickStore("pickRecent", []);
  const nav = $("vsfDlgCats"), list = $("vsfDlgRows"), keep = list.scrollTop;
  nav.textContent = ""; list.textContent = ""; PICK.host = null;
  if (!VSF_LIB) { list.appendChild(el("div", "pick-empty", "Loading the filter list… (the first time after plugins changed, every filter is tested once: up to a minute)")); pickFoot(0); return; }
  const usable = PICK.items.filter(pickUsable), hiddenN = PICK.items.length - usable.length;
  const counts = {}; for (const f of usable) counts[pickTask(f)] = (counts[pickTask(f)] || 0) + 1;
  const favItems = usable.filter((f) => fav.includes(f.pickId)), recItems = recent.map((id) => usable.find((f) => f.pickId === id)).filter(Boolean);
  const catBtn = (key, name, n, tip) => {
    const b = el("button", "pick-cat" + (PICK.cat === key && !words.length ? " on" : "") + (n === 0 ? " empty" : ""));
    b.append(el("span", null, name)); if (n !== "") b.append(el("small", null, String(n))); b.title = tip || "";
    b.onclick = () => { PICK.cat = key; PICK.sel = null; $("vsfDlgSearch").value = ""; pickRender(); $("vsfDlgRows").scrollTop = 0; };
    nav.appendChild(b);
  };
  catBtn("suggest", "Suggested", "", "What fits at the place this filter goes");
  catBtn("fav", "Favorites", favItems.length); catBtn("recent", "Recent", recItems.length);
  nav.appendChild(el("div", "pick-sep"));
  for (const t of PICK_TASKS) catBtn(t.key, t.name, counts[t.key] || 0);
  const adv = el("label", "pick-adv"), cb = el("input"); cb.type = "checkbox"; cb.checked = PICK.showUntested;
  adv.title = "Also list the filters that are not tested on this computer: they may need settings or not work";
  cb.onchange = () => { PICK.showUntested = cb.checked; pickRender(); };
  adv.append(cb, el("span", null, hiddenN || PICK.showUntested ? `Show untested filters${hiddenN ? " (" + hiddenN + ")" : ""}` : "Show untested filters"));
  nav.appendChild(adv);
  // the list
  const code = PICK.items.find((f) => f.kind === "code");
  const section = (title) => list.appendChild(el("div", "pk-sec", title));
  const rows = (items, k) => { for (const f of items) list.appendChild(pickRow(f, fav, k)); };
  if (code && !words.length) rows([code], "my");
  let shown = 0;
  if (words.length) {
    const hit = usable.filter((f) => pickMatch(f, words));
    const w0 = words[0];
    hit.sort((a, b) => (b.name.toLowerCase().includes(w0) - a.name.toLowerCase().includes(w0)) || a.name.localeCompare(b.name));
    section(`${hit.length} match${hit.length === 1 ? "" : "es"}`); rows(hit); shown = hit.length;
    if (!hit.length) list.appendChild(el("div", "pick-empty", "Nothing found. Try other words, like a plugin name or what the filter does."));
    const hidHit = hiddenN ? PICK.items.filter((f) => !pickUsable(f) && pickMatch(f, words)).length : 0;
    if (hidHit) { const b = el("button", "link pick-more", `${hidHit} untested match${hidHit > 1 ? "es are" : " is"} hidden - show them`); b.onclick = () => { PICK.showUntested = true; pickRender(); }; list.appendChild(b); }
  } else if (PICK.cat === "suggest") {
    const sg = pickSuggest(usable);
    section(`Suggested ${VSFB.g ? vsfWhere(VSFB.g) : "here"}`); rows(sg); shown = sg.length;
    if (favItems.length) { section("Your favorites"); rows(favItems.slice(0, 5)); shown += Math.min(5, favItems.length); }
    if (recItems.length) { section("Recent"); rows(recItems.slice(0, 5)); shown += Math.min(5, recItems.length); }
    if (!sg.length && !favItems.length && !recItems.length) list.appendChild(el("div", "pick-empty", "Pick a category on the left, or search."));
  } else {
    const pool = PICK.cat === "fav" ? favItems : PICK.cat === "recent" ? recItems : usable.filter((f) => pickTask(f) === PICK.cat && f.kind !== "code");
    if (PICK.cat !== "recent") pool.sort((a, b) => ((a.kind === "eva" ? 0 : 1) - (b.kind === "eva" ? 0 : 1)) || a.name.localeCompare(b.name));
    rows(pool); shown = pool.length;
    if (!pool.length) list.appendChild(el("div", "pick-empty", PICK.cat === "fav" ? "No favorites yet: ☆ on a filter stars it." : PICK.cat === "recent" ? "Nothing added yet." : "Nothing here."));
  }
  vsfAiBar(); vsfMyBar();
  pickFoot(shown);
  if (PICK.sel && !PICK.host) PICK.sel = null;
  pickSide();
  list.scrollTop = keep;
  const s = list.querySelector(".pk-item.open"); if (s && !keep) s.scrollIntoView({ block: "nearest" });
}
function pickPreviewSpec(f) {
  if (f.kind === "eva") return { type: f.id, p: {} };
  if (f.kind === "tpl" || f.kind === "node") return { type: "code", p: { code: f.code } };
  const p = { call: f.call, args: { ...(f.defaults || {}) } };
  for (const k of ["formats", "adapt", "prep"]) if (f[k] !== undefined) p[k] = f[k];
  return { type: f.kind, p };
}
// ---- the details inside an open row: what it does, its settings, the code it adds
function pickSide() {
  if (PICK.only === "ai") return mlSide();
  const side = PICK.host; if (!side) return;
  side.textContent = ""; side.className = "pk-x";
  const f = PICK.sel; if (!f) return;
  const t0 = el("div", "mono dim small", f.kind === "eva" ? "an EVA toolkit stage" : (f.kind === "tpl" || f.kind === "node") ? "Python code" + (f.kind === "node" ? " · your custom filter" : "") : (f.call || "") + (f.plugin ? " · " + f.plugin : ""));
  side.appendChild(t0);
  const d = pickDesc(f); if (d) side.appendChild(el("div", "pick-ddesc", d));
  if (f.note && f.note !== d) side.appendChild(el("div", "pick-ddesc dim", f.note));
  if (f.kind === "tpl" || f.kind === "node") { const pre = el("pre", "flt-code full tpl"); pre.innerHTML = pyHighlight(f.code); side.appendChild(pre); }
  else if (f.kind === "eva") {
    const ps = (f.block.params || []).filter((q) => !q.show);
    if (ps.length) { const t2 = el("div", "pick-args"); for (const q of ps) t2.append(el("span", null, q.label), el("span", "dim", q.kind === "choice" ? ((q.options || []).find((o) => o[0] === q.default) || [0, q.default])[1] : String(q.default))); side.appendChild(t2); }
  } else if ((f.args || []).length) {
    const t2 = el("div", "pick-args");
    for (const a of f.args) {
      const clipArg = f.kind === "vs" ? (a.type || "").startsWith("vnode") : /VideoNode/.test(a.type || "");
      const def = (f.defaults && f.defaults[a.name] !== undefined) ? String(f.defaults[a.name])
        : a.auto ? "made automatically" : f.kind === "vs" ? (a.opt ? "default" : "required") : (a.required ? "required" : String(a.default ?? ""));
      const v = el("span", def === "required" ? "req" : clipArg ? "clip" : "dim", def);
      t2.append(el("span", "mono", a.name), v);
    }
    side.appendChild(t2);
  }
  if (f.status === "args") side.appendChild(el("div", "vsf-warn", "You fill in: " + (f.needs || vsfRequired(f).join(", ")) + " - after adding it, in its settings."));
  const spec = pickPreviewSpec(f);
  if (["vs", "jet", "my"].includes(f.kind)) {
    side.appendChild(el("div", "pick-code-h", "Added as this code - edit its values after adding"));
    const pre = el("pre", "flt-code full tpl"); pre.innerHTML = pyHighlight(filterTemplate(f)); side.appendChild(pre);
  } else if (f.kind !== "tpl" && f.kind !== "node") {
    side.appendChild(el("div", "pick-code-h", "In the script (click to copy)"));
    side.appendChild(filterCodeEl(spec.type, spec.p, f.kind === "eva" ? f.name : "", true));
  }
  if (f.formats && f.formats.length) side.appendChild(el("div", "dim small", "Works on " + f.formats.slice(0, 6).join(", ") + (f.formats.length > 6 ? " …" : "") + " (other formats are converted for it)."));
  if (f.kind === "node") {                             // your custom filter: delete it from the library
    const del = el("button", "ghost", "Delete from my filters"); del.title = "Delete this custom filter from the library (filters already added stay)";
    del.onclick = async () => { if (!confirm(`Delete "${f.name}" from your filters?`)) return; const r = await rpc("my_node_delete", { name: f.name }); PICK.sel = null; vsfNodesSet(r.nodes); };
    side.appendChild(del);
  }
}
// ---- the engines of an AI model: Automatic (builds the first time) or a built one; details, build a new one, delete
const engShape = (e) => e.dynamic ? `dynamic ${e.dynamic.min[2]}×${e.dynamic.min[3]} – ${e.dynamic.max[2]}×${e.dynamic.max[3]}` : `static ${e.shape ? e.shape.join("×") : "?"}`;
function engSettingsText(r) {
  const s = r.settings || {};
  const shape = r.profile ? `dynamic ${r.profile[0][2]}×${r.profile[0][3]} – ${r.profile[2][2]}×${r.profile[2][3]}` : "static: one engine per picture size";
  return `${s.precision} · ${shape} · level ${s.opt_level} · ${s.workspace ? (s.workspace / 1024).toFixed(s.workspace % 1024 ? 1 : 0) + " GB" : "auto"} workspace`;
}
async function pickEngines(f, host) {              // redraws the engine section without making the pane jump (height and scroll kept meanwhile)
  let sc = host.parentElement;
  while (sc && !/(auto|scroll)/.test(getComputedStyle(sc).overflowY)) sc = sc.parentElement;
  const top = sc ? sc.scrollTop : 0, hold = host.offsetHeight;
  if (hold) host.style.minHeight = hold + "px";
  try { await pickEnginesDraw(f, host); }
  finally { host.style.minHeight = ""; if (sc) sc.scrollTop = top; }
}
async function pickEnginesDraw(f, host) {
  if (!host.childNodes.length) host.textContent = "Looking for built engines…";
  const w = S.info ? S.info.width : 720, h = S.info ? S.info.height : 480;
  let r;
  try { r = await rpc("ai_engines", { model: f.path, engine: PICK.eng[f.path] || null, w, h }); } catch { host.textContent = "The engines could not be listed (see the log)."; return; }
  if (!PICK.sel || PICK.sel.pickId !== f.pickId) return;                      // another model was picked meanwhile
  host.textContent = "";
  if (r.error) { host.appendChild(el("div", "dim small", r.error)); return; }
  if (typeof ML !== "undefined") { ML.status[f.path] = mlSummary(r.engines); mlBadges(); }      // the library table shows what this pane found
  const head = el("div", "pe-sec"); head.append(el("span", null, "ENGINE"), el("i"), el("span", "dim", `TensorRT · ${r.gpu} · ${r.trt}`)); host.appendChild(head);
  const mi = r.model.info || {}, chips0 = el("div", "pe-chips");
  for (const t of [mi.kind === "onnx" ? "ONNX" : `PyTorch${mi.arch ? " · " + mi.arch : ""}`, mi.scale ? `${mi.scale}x` : null, mi.fixed ? `fixed input ${mi.fixed[0]}×${mi.fixed[1]}` : "any input size",
                   mi.vsr ? `video model: ${mi.frames || "?"} frames in` : null, `model file: ${mi.precision || "?"}`, `${r.model.mb} MB`]) if (t) chips0.appendChild(el("span", "bd", t));
  if (r.input) chips0.appendChild(el("span", "bd ok", `for this video: input ${r.input.join("×")}`));
  host.appendChild(chips0);
  if (S.backend && S.backend !== "tensorrt") host.appendChild(el("div", "dim small", "Engines are used with the TensorRT backend (Settings)."));
  const refresh = () => pickEngines(f, host);
  const eng = r.engines, anyCurrent = eng.some((e) => e.current);
  const B = PICK.building;
  if (B && B.path === f.path) {                     // a build asked for here is running: its progress
    const bx = el("div", "pe-build");
    const top = el("div", "pe-build-top");
    const stop = el("button", "pe-stop", "Stop"); stop.title = "Stop the build"; stop.onclick = () => rpc("cancel", {}).catch(() => {});
    top.append(el("b", null, "⚒ Building the engine…"), stop);
    const bar = el("div", "pe-bar big"), fill = el("i"); fill.id = "peBuildFill"; bar.appendChild(fill);
    const txt = el("div", "pe-s"); txt.id = "peBuildText";
    bx.append(top, bar, txt); host.appendChild(bx);
    pickEngineProgressUi();
  }
  if (!(B && B.path === f.path) && !(S.backend && S.backend !== "tensorrt")) {      // the one thing most people come here for
    const fit = eng.find((e) => e.usable && e.fits), bar2 = el("div", "pe-now");
    if (fit) {
      bar2.append(el("span", "bd ok", "✓ Engine ready for this video"), el("span", "dim small", `${fit.precision.toUpperCase()} · ${engShape(fit)} · ${fit.mb} MB`));
    } else {
      const go = el("button", "primary", `⚒ Build the engine for this video${r.input ? " (" + (mi.fixed ? r.input[3] + "×" + r.input[2] : r.input[3] - 32 + "×" + (r.input[2] - 32)) + ")" : ""}`);
      go.title = "Builds it now with the build settings below, so nothing waits when you export or play (once, up to a few minutes; Stop is on the bar)";
      go.onclick = () => pickEngineChosen(f, PICK.eng[f.path] || { ...r.settings, profile: undefined }, true, refresh, true);
      bar2.append(go, el("span", "dim small", "or pick one that is built, below"));
    }
    host.appendChild(bar2);
  }
  // Automatic
  const auto = el("div", "pe-opt" + (anyCurrent ? "" : " sel"));
  auto.append(el("span", "pe-r"));
  const am = el("div"); am.append(el("b", null, "Automatic"),
    el("div", "pe-s", anyCurrent ? "Uses the engine that matches these settings; builds one if it is missing." : "Builds the engine the first time it is needed (once, up to a few minutes)."));
  const set = el("div", "pe-s"); set.append("Build settings: " + engSettingsText(r) + "  ");
  const edit = el("button", "link", "Edit…"); edit.title = "Precision, static or dynamic, optimisation level, workspace, trtexec command";
  edit.onclick = (e) => { e.stopPropagation(); vsfEnginePending(f.path, f.name, { ...r.settings, profile: undefined }, (e2, build) => pickEngineChosen(f, e2, build, refresh)); };
  set.appendChild(edit); am.appendChild(set);
  auto.append(am, el("span", "bd", "default"));
  auto.onclick = () => { delete PICK.eng[f.path]; refresh(); };
  host.appendChild(auto);
  if (!eng.length) host.appendChild(el("div", "pe-s", "No engine of this model is built yet."));
  // the built ones
  for (const e of eng) {
    const row = el("div", "pe-opt" + (e.current ? " sel" : "") + (e.usable ? "" : " dim"));
    row.append(el("span", "pe-r"));
    const m = el("div");
    m.append(el("b", null, `Built engine · ${e.dynamic ? `${e.dynamic.min[2]}–${e.dynamic.max[2]} (dynamic)` : mi.fixed ? `${e.shape ? e.shape[3] : "?"} × ${e.shape ? e.shape[2] : "?"} (the model's own size)` : `${(e.shape ? e.shape[3] - 32 : "?")} × ${(e.shape ? e.shape[2] - 32 : "?")} picture`}`));
    const chips = el("div", "pe-chips");
    const chip = (t, c) => chips.appendChild(el("span", "bd" + (c ? " " + c : ""), t));
    if (e.current) chip("in use", "ac"); else if (e.fits) chip("matches this video", "ok"); else if (e.usable && !e.dynamic) chip("for another picture size");
    if (!e.usable) chip(e.why, "wa");
    chip(e.precision); chip(engShape(e)); chip(`level ${e.opt_level}`); chip(`${e.mb} MB`); chip(`built ${e.built}`);
    if (e.meta && e.meta.seconds) chip(`${Math.floor(e.meta.seconds / 60)} min ${Math.round(e.meta.seconds % 60)} s to build`);
    m.appendChild(chips);
    const btns = el("span", "pe-btns");
    const info = el("button", "pe-ib", "ⓘ"); info.title = "Details";
    info.onclick = (ev) => { ev.stopPropagation(); PICK.engOpen[e.file] = !PICK.engOpen[e.file]; refresh(); };
    const del = el("button", "pe-ib", "🗑"); del.title = "Delete this engine";
    del.onclick = async (ev) => {
      ev.stopPropagation();
      if (e.usable && !confirm(`Delete this engine (${e.mb} MB)?
It is built again the next time it is needed.`)) return;
      await rpc("ai_engine_delete", { files: [e.file] }); refresh();
    };
    btns.append(info, del);
    row.append(m, btns);
    if (e.usable) row.onclick = async () => {
      const p = await rpc("ai_engine_pick", { model: f.path, file: e.file });
      if (p.engine) { PICK.eng[f.path] = p.engine; refresh(); }
      if (!e.dynamic && !e.fits) status(`That engine is for ${mi.fixed ? e.shape[3] : e.shape[3] - 32} × ${mi.fixed ? e.shape[2] : e.shape[2] - 32} pictures: its settings are used, and each picture size gets the engine that matches it.`);
    };
    host.appendChild(row);
    if (PICK.engOpen[e.file]) {
      const d = el("div", "pe-detail");
      const L = (k, v) => d.append(el("span", "dim", k), el("span", "mono", String(v)));
      L("file", e.file); L("precision", e.precision + (e.precision === "fp32" ? (e.tf32 ? " (TF32 on)" : " (TF32 off)") : "")); L("optimisation level", e.opt_level);
      if (e.meta && e.meta.workspace) L("workspace", `${e.meta.workspace} MB`);
      if (e.dynamic) L("sizes (min / opt / max)", `${e.dynamic.min.join("×")} / ${e.dynamic.opt.join("×")} / ${e.dynamic.max.join("×")}`); else L("input", (e.shape || []).join("×"));
      L("TensorRT", e.trt); L("GPU", e.gpu); L("size", `${e.mb} MB`); L("built", e.built + (e.meta && e.meta.seconds ? ` · ${e.meta.seconds} s` : " · build time not recorded"));
      host.appendChild(d);
    }
  }
  // actions
  const acts = el("div", "pe-acts");
  const build = el("button", null, "⚒ Build a new engine…");
  build.disabled = !!(B && B.path === f.path);
  build.onclick = () => vsfEnginePending(f.path, f.name, { ...r.settings, profile: undefined }, (e2, doBuild) => pickEngineChosen(f, e2, doBuild, refresh, true));
  acts.appendChild(build);
  const openDir = el("button", null, "Open engine folder"); openDir.title = "Show the folder the TensorRT engines are kept in";
  openDir.onclick = async () => { const d = await rpc("engines_dir", {}); if (d && d.path) window.api.showPath(d.path); };
  acts.appendChild(openDir);
  const bad = eng.filter((e) => !e.usable);
  if (bad.length) {
    const b2 = el("button", null, `Delete the ${bad.length} that cannot be used`);
    b2.onclick = async () => { if (confirm(`Delete ${bad.length} engine${bad.length > 1 ? "s" : ""} this app cannot use (${bad.reduce((a, e) => a + e.mb, 0).toFixed(0)} MB)?`)) { await rpc("ai_engine_delete", { files: bad.map((e) => e.file) }); refresh(); } };
    acts.appendChild(b2);
  }
  host.appendChild(acts);
  const disk = el("div", "pe-disk"); const bar = el("div", "pe-bar"), fill = el("i"); fill.style.width = Math.min(100, 100 * r.total_mb / Math.max(1, r.folder_mb)) + "%"; bar.appendChild(fill);
  disk.append(bar, el("span", "dim", `${eng.length} engine${eng.length === 1 ? "" : "s"} for this model · ${r.total_mb} MB of ${(r.folder_mb / 1000).toFixed(1)} GB in engines\\`));
  host.appendChild(disk);
}
// ---- model groups: your own collections of models, to keep a long library in order (S.ai_groups = [{id, name, models: [model names]}])
const aiGroups = () => (S.ai_groups = S.ai_groups || []);
const aiInGroup = (gid, f) => { const g = aiGroups().find((x) => x.id === gid); return !!g && g.models.includes(f.name); };
const aiGroupsOf = (f) => aiGroups().filter((g) => g.models.includes(f.name));
function aiGroupAdd(name, model) {
  name = String(name || "").trim(); if (!name) return null;
  let g = aiGroups().find((x) => x.name.toLowerCase() === name.toLowerCase());
  if (!g) { g = { id: "g" + Date.now().toString(36), name, models: [] }; aiGroups().push(g); }
  if (model && !g.models.includes(model)) g.models.push(model);
  saveSettings(); return g;
}
function aiGroupToggle(g, model) {
  g.models = g.models.includes(model) ? g.models.filter((m) => m !== model) : [...g.models, model];
  saveSettings(); pickRender(); pickSide();
}
function aiNameInput(placeholder, onDone) {          // a small name field (prompt() does not exist in the app window)
  const inp = el("input", "pick-gin"); inp.type = "text"; inp.placeholder = placeholder; inp.spellcheck = false;
  inp.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") onDone(inp.value); else if (e.key === "Escape") onDone(""); };
  inp.onblur = () => { if (!inp.value.trim()) onDone(""); };
  setTimeout(() => inp.focus(), 0);
  return inp;
}
function aiGroupNav(nav) {                           // left column: Model groups (click one to show only its models)
  nav.appendChild(el("div", "pick-sec", "Model groups"));
  for (const g of aiGroups()) {
    const b = el("button", "pick-cat" + (PICK.grp === g.id ? " on" : ""));
    const x = el("span", "pick-gx", "✕"); x.title = "Delete this group (the models stay in the library)";
    x.onclick = (e) => { e.stopPropagation(); if (!confirm(`Delete the group "${g.name}"? The models stay in the library.`)) return; S.ai_groups = aiGroups().filter((q) => q !== g); if (PICK.grp === g.id) PICK.grp = null; saveSettings(); pickRender(); };
    b.append(el("i", null, "▤"), el("span", null, g.name), el("small", null, String(g.models.length)), x);
    b.title = "Show only the models of this group"; b.onclick = () => { PICK.grp = PICK.grp === g.id ? null : g.id; pickRender(); };
    nav.appendChild(b);
  }
  if (PICK.newGroup) { nav.appendChild(aiNameInput("Group name, Enter", (v) => { PICK.newGroup = false; const g = aiGroupAdd(v); if (g) PICK.grp = g.id; pickRender(); })); return; }
  const add = el("button", "pick-gadd", "+ Create a model group"); add.onclick = () => { PICK.newGroup = true; pickRender(); };
  nav.appendChild(add);
}
function aiGroupSection(f) {                         // the side pane: which groups this model is in
  const box = el("div", "pe-src"); box.appendChild(el("div", "pe-sec", "GROUPS"));
  const row = el("div", "pe-chips");
  for (const g of aiGroups()) {
    const on = g.models.includes(f.name), b = el("button", "pick-gchip" + (on ? " on" : ""), (on ? "✓ " : "") + g.name);
    b.onclick = () => aiGroupToggle(g, f.name); row.appendChild(b);
  }
  if (PICK.newGroupFor === f.name) row.appendChild(aiNameInput("New group, Enter", (v) => { PICK.newGroupFor = null; const g = aiGroupAdd(v, f.name); pickRender(); pickSide(); }));
  else { const n = el("button", "pick-gchip add", "+ New group"); n.onclick = () => { PICK.newGroupFor = f.name; pickSide(); }; row.appendChild(n); }
  box.appendChild(row); return box;
}
function aiSourceSection(f) {                      // which file of this model is used: one row per file, you choose (the best fit is only the one shown chosen first)
  const box = el("div", "pe-src"), w = S.info ? S.info.width : 0, h = S.info ? S.info.height : 0;
  const cur = PICK.src[f.pickId] && f.variants.some((v) => v.path === PICK.src[f.pickId]) ? PICK.src[f.pickId] : aiAuto(f, w, h).path;
  box.appendChild(el("div", "pe-sec", "SOURCE"));
  const row = (sel, title, sub, click) => {
    const r = el("div", "pe-opt" + (sel ? " sel" : "")); r.append(el("span", "pe-r"));
    const m = el("div"); m.append(el("b", null, title), el("div", "pe-s", sub)); r.append(m); r.onclick = click; box.appendChild(r);
  };
  const pick = (path) => { PICK.src[f.pickId] = path; if (typeof ML !== "undefined") ML.statusKey = ""; pickRender(); };
  for (const v of f.variants) row(cur === v.path, aiVariantLabel(v), `${v.file} · ${v.mb} MB`, () => pick(v.path));
  return box;
}
function aiHide(f) {
  const paths = (f.variants || [f]).map((v) => v.path);
  S.ai_files = (S.ai_files || []).filter((q) => !paths.includes(q));
  S.ai_hidden = [...new Set([...(S.ai_hidden || []), ...paths])];
  if (PICK.sel && PICK.sel.pickId === f.pickId) PICK.sel = null;
  vsfAiReload(); status(`${f.name} removed from the library (the files are still on disk). "Show hidden" in the bar brings it back.`, "ok");
}
async function pickEngineChosen(f, e2, doBuild, refresh, force) {     // the engine window was saved (and maybe "Save & build now")
  PICK.eng[f.path] = e2;
  if (!doBuild) { refresh(); return; }
  const w = (S.info && S.info.width) || 720, h = (S.info && S.info.height) || 480;
  PICK.building = { path: f.path, frac: 0, phase: "Starting", t0: Date.now(), n: 1 };
  PICK.building.timer = setInterval(pickEngineProgressUi, 1000);
  refresh();
  status(`Building the engine of ${f.name} (${w}x${h}) - see the bar in the library`);
  try {
    const r = await rpc("build_ai_engine", { model: f.path, engine: e2, w, h, backend: S.backend });
    if (r && r.error) { status(r.error, "err"); log(r.error, "err"); }
    else { status(r && r.note ? `${f.name}: ${r.note}` : `Engine ready: ${f.name}`, "ok"); if (r && r.note) log(r.note); }
  } catch { /* logged */ }
  clearInterval(PICK.building.timer); PICK.building = null;
  refresh();
}
// "engine_build" events from the engine (TensorRT's progress monitor): the bar in the model's pane
function pickEngineProgress(m) {
  const B = PICK.building; if (!B) return;
  B.frac = Math.max(B.frac || 0, m.frac || 0); B.phase = m.phase || B.phase; B.n = m.build || B.n;
  pickEngineProgressUi();
}
function pickEngineProgressUi() {
  const B = PICK.building, fill = $("peBuildFill"), txt = $("peBuildText");
  if (!B || !fill || !txt) return;
  const sec = Math.round((Date.now() - B.t0) / 1000);
  fill.style.width = Math.round(100 * (B.frac || 0)) + "%";
  txt.textContent = `${Math.round(100 * (B.frac || 0))} %  ·  ${B.phase}  ·  ${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}` + (B.n > 1 ? `  ·  engine ${B.n} (the model is also checked against another precision)` : "");
}
function pickAdd(f) {
  if (f.kind === "ai" && typeof mlTouch === "function") mlTouch(f.name);
  pickSave("pickRecent", [f.pickId, ...pickStore("pickRecent", []).filter((x) => x !== f.pickId)].slice(0, 12));
  const fn = VSFB.onAdd;
  VSFB.fresh = null;                                    // something is added: the new group stays (the library stays open too: it closes with its X)
  f = aiResolve(f);
  if (fn) { fn(f); return; }
  if (VSFB.replace) { vsfReplaceDo(VSFB.replace, f); return; }
  let g = VSFB.g && S.vs_groups.find((x) => x.id === VSFB.g.id);           // the live group (adding replaces S.vs_groups with copies)
  if (!g) { g = vsfNewGroup("colour"); S.vs_groups.push(g); VSFB.g = g; const dl = $("vsfDlgFor"); if (dl) dl.textContent = "→ " + vsfWhere(g); }
  if (VSFB.newEach && g.filters.length) {               // opened by "+ Add a filter": every filter is a step of its own (one node each), in the order added
    const ng = vsfNewGroup(g.after, []); ng.own_ivtc = g.own_ivtc;
    S.vs_groups.push(ng); vsgChanged(); g = S.vs_groups.find((x) => x.id === ng.id) || ng;
  }
  VSFB.g = g;
  if (f.kind === "eva" || f.kind === "tpl" || f.kind === "node") vsfAddBlock(g, f); else vsfAddTo(g, f);
  status(`${f.name} added.`, "ok");
}
// ---- a filter's script text: the VapourSynth line(s) it adds (shown in the library and in each group)
function pyVal(v, raw) {                              // a setting as Python: plugin values are typed as text in the form
  if (v === true || v === false) return v ? "True" : "False";
  if (typeof v === "number") return String(v);
  const t = String(v).trim();
  if (raw) return t;                                   // vs-jetpack: the field is already Python
  if (/^-?\d+(\.\d+)?$/.test(t)) return t;
  if (/^(true|false)$/i.test(t)) return t[0].toUpperCase() + t.slice(1).toLowerCase();
  if (/^-?[\d.]+(\s*,\s*-?[\d.]+)+$/.test(t)) return "[" + t.split(",").map((x) => x.trim()).join(", ") + "]";
  if (t.startsWith("@")) return t.slice(1);            // @group / @prev / @self: the clips the app passes in
  return "'" + t.replace(/\\/g, "\\\\").replace(/'/g, "\\'") + "'";
}
function filterCode(type, p, label) {
  p = p || {};
  const args = Object.entries(p.args || {}).filter(([, v]) => v !== "" && v != null);
  if (type === "code") {
    const c = (p.code || (p.args && p.args.code) || "clip = clip").trim();
    if (/^\s*#\s*avisynth\b/i.test(c)) return 'clip = dr.avisynth(clip, job, r"""\n' + c + '\n""")';   // an AviSynth script in the Python script window
    return c;
  }
  if (type === "vs") return `clip = core.${p.call}(clip${args.map(([k, v]) => `, ${k}=${pyVal(v)}`).join("")})`;
  if (type === "jet") { const mod = p.call.split(".")[0]; return `import ${mod}\nclip = ${p.call}(clip${args.map(([k, v]) => `, ${k}=${pyVal(v, true)}`).join("")})`; }
  const dict = (o) => "{" + Object.entries(o).map(([k, v]) => `'${k}': ${typeof v === "object" && v ? JSON.stringify(v).replace(/"/g, "'") : pyVal(v)}`).join(", ") + "}";
  if (type === "ai" || type === "my")
    return `clip = dr.block(clip, job, '${type}', {'call': '${p.call}', 'args': ${dict(p.args || {})}}, ctx)` + (label ? `   # ${label}` : "");
  return `clip = dr.block(clip, job, '${type}', ${dict(p)}, ctx)` + (label ? `   # ${label}` : "");
}
// ---- a filter as an editable code template: its settings as variables with their defaults and what they take,
// then the call using them (and the format it needs) - what a filter becomes when you add it
const PICK_DOCS = { vs_tiletools: "https://github.com/pifroggi/vs_tiletools", vs_undistort: "https://github.com/pifroggi/vs_undistort",
                    vsdenoise: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack", vsdeband: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack",
                    vstools: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack", vsmasktools: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack",
                    vsaa: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack", vsdehalo: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack",
                    vsdeinterlace: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack", vsscale: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack",
                    vsrgtools: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack", vskernels: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack",
                    vsexprtools: "https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack" };
function wrapComment(text, width = 96) {
  const out = []; let line = "#";
  for (const w of String(text).replace(/\s+/g, " ").trim().split(" ")) {
    if ((line + " " + w).length > width) { out.push(line); line = "#"; }
    line += " " + w;
  }
  if (line !== "#") out.push(line);
  return out;
}
function filterTemplate(f) {
  const jet = f.kind === "jet", my = f.kind === "my", mod = (f.call || "").split(".")[0];
  const L = [`# ${f.name || f.call}  -  ${jet ? f.call + " (vs-jetpack style)" : my ? f.call + " (your filter)" : "core." + f.call + " (plugin " + (f.plugin || mod) + ")"}`];
  if (PICK_DOCS[mod]) L.push(`# Docs: ${PICK_DOCS[mod]}`);
  const d = (f.doc || "").trim(); if (d) L.push(...wrapComment(d));
  if (f.note && f.note !== d) L.push(...wrapComment(f.note));
  L.push("");
  const all = f.args || [];
  const isClip = (a) => (jet ? /VideoNode/.test(a.type || "") : (a.type || "").startsWith("vnode"));
  // the app's shortcuts written out as code: picture size, NTSC / PAL, "this clip"
  const TOK = { "@w": "clip.width", "@h": "clip.height", "@std": "('pal' if dr.is_pal(job) else 'ntsc')", "@self": "clip", "@group": "clip", "@prev": "clip",
                w: "clip.width", h: "clip.height", current: "clip", group: "clip", prev: "clip" };
  const rawDefault = (a) => (f.defaults && f.defaults[a.name] !== undefined ? String(f.defaults[a.name]) : jet ? (a.default ?? "") : "");
  const tokenOf = (a) => { const v = rawDefault(a).trim(); return TOK[v] || null; };
  // when the app's own runner is needed: helper clips it makes (MVTools super / vectors, AWarp's mask), a step it runs
  // first (scene detection), or a filter that only takes grey pictures (the runner puts the colour back afterwards)
  const grayOnly = f.formats && f.formats.length && f.formats.every((x) => /^GRAY/.test(x));
  const viaApp = (!jet && !my && (all.some((a) => a.auto) || grayOnly)) || !!f.prep;
  const args = all.filter((a) => !a.auto);
  const plain = (v) => /^(None|True|False|-?\d+(\.\d+)?(e-?\d+)?|'[^'<>]*'|"[^"<>]*"|\[[^<>]*\]|\([^<>]*\))$/.test(String(v).trim());
  const val = (a) => {
    if (viaApp && /^@/.test(rawDefault(a).trim())) return `'${rawDefault(a).trim()}'`;   // the app's runner reads its own shortcuts
    const t = tokenOf(a); if (t) return t;
    if (f.defaults && f.defaults[a.name] !== undefined) return jet ? String(f.defaults[a.name]) : pyVal(f.defaults[a.name]);
    if (jet || my) return a.default !== "" && a.default != null ? String(a.default) : "None";
    return "None";
  };
  const kept = jet ? args.filter((a) => !tokenOf(a) && !(f.defaults && f.defaults[a.name] !== undefined) && a.default !== "" && a.default != null && !plain(a.default)) : [];
  const used = args.filter((a) => !kept.includes(a));
  const hint = (a) => {
    if (tokenOf(a)) return { "clip.width": "the picture's width", "clip.height": "the picture's height", clip: "this clip" }[tokenOf(a)] || "NTSC or PAL";
    const t = String(a.type || "").replace(/vapoursynth\./g, "").replace(/<class '([^']+)'>/g, "$1");
    const req = jet || my ? a.required : !a.opt;
    return (isClip(a) ? "a clip (clip = the picture here)" : t.slice(0, 48)) + (req ? " · needed" : jet || my ? "" : " · None = the plugin's own default");
  };
  const w = Math.max(8, ...used.map((a) => a.name.length));
  const lines = used.map((a) => [`${a.name.padEnd(w)} = ${val(a)}`, hint(a)]);
  const cw = Math.max(0, ...lines.map((l) => l[0].length)) + 2;
  for (const [code, h] of lines) L.push(`${code.padEnd(cw)}# ${h}`);
  if (kept.length) {
    L.push("# kept at their defaults (not plain values - pass your own in the call below if you need to):");
    const short = (v) => String(v).replace(/ object at 0x[0-9A-Fa-f]+/g, "").replace(/<class '([^']+)'>/g, "$1").replace(/<(\w+\.\w+): [^>]*>/g, "$1")
      .replace(/^<|>$/g, "").replace(/\b[a-z_]+\.(?:[a-z_]+\.)*([A-Z]\w*)/g, "$1").slice(0, 70);
    for (const a of kept) L.push(`#   ${a.name} = ${short(a.default)}`);
  }
  if (args.length) L.push("");
  if (jet) L.push(`import ${mod}`);
  if (viaApp || my) {                                  // through the app's runner (it makes what the filter needs)
    const extra = ["formats", "adapt", "prep"].filter((k) => f[k] !== undefined).map((k) => `, '${k}': ${JSON.stringify(f[k]).replace(/"/g, "'")}`).join("");
    const why = all.some((a) => a.auto) ? "the app makes its helper clips (" + all.filter((a) => a.auto).map((a) => a.name).join(", ") + ")"
      : f.prep ? "the app marks scene changes first" : grayOnly ? "it works on the brightness; the app keeps the colour" : "your filter, run by the app";
    L.push(`# run by the app: ${why}`);
    L.push(`clip = dr.block(clip, job, '${f.kind}', {'call': '${f.call}', 'args': {${used.map((a) => `'${a.name}': ${a.name}`).join(", ")}}${extra}}, ctx)`);
    return L.join("\n");
  }
  // the format it works in (the app turns the result back into the chain's own format afterwards)
  const usual = ["YUV420P16", "YUV444P16"];
  const need = f.adapt || (f.formats && f.formats.length && !usual.every((x) => f.formats.includes(x)) ? f.formats[0] : null);
  if (need) {
    if (/^RGB/.test(need)) L.push(`clip = core.resize.Bilinear(clip, format=vs.${need}, matrix_in_s="170m")   # it works in ${need}`);
    else L.push(`clip = core.resize.Bilinear(clip, format=vs.${need})   # it works in ${need}`);
  }
  const pos = used.filter((a) => a.pos), kw = used.filter((a) => !a.pos);
  const callArgs = ["clip", ...pos.map((a) => a.name), ...kw.map((a) => `${a.name}=${a.name}`)].join(", ");
  L.push(`clip = ${jet ? f.call : "core." + f.call}(${callArgs})`);
  if (need) L.push("# the app turns the result back into the chain's own format by itself");
  return L.join("\n");
}
// Undo / redo (Ctrl+Z, Ctrl+Y, Ctrl+Shift+Z) for a code box. The browser's own undo is lost whenever the box is changed by code (Tab, Enter,
// completion, loading a script) or the card is redrawn, so the box keeps its own history. `key` names the history so a redrawn node keeps it.
const UNDO_KEEP = new Map();
function codeUndo(ta, key, afterChange) {
  const st = (key && UNDO_KEEP.get(key)) || { stack: [], i: -1 };
  if (key) UNDO_KEEP.set(key, st);
  let timer = 0;
  const snap = () => {
    clearTimeout(timer); timer = 0;
    const top = st.stack[st.i];
    if (top && top.v === ta.value) { top.s = ta.selectionStart; top.e = ta.selectionEnd; return; }
    st.stack.length = st.i + 1;                       // a new edit drops the redo steps
    st.stack.push({ v: ta.value, s: ta.selectionStart, e: ta.selectionEnd });
    if (st.stack.length > 400) st.stack.shift();
    st.i = st.stack.length - 1;
  };
  const go = (d) => {
    snap();                                           // what is typed now becomes a step first
    const j = st.i + d;
    if (j < 0 || j >= st.stack.length) return;
    st.i = j;
    const t = st.stack[j];
    ta.value = t.v; ta.setSelectionRange(t.s, t.e);
    ta.dispatchEvent(new Event("input")); ta.dispatchEvent(new Event("change"));
    if (afterChange) afterChange();
  };
  if (!st.stack.length || st.stack[st.i].v !== ta.value) { st.stack.length = st.i + 1; st.stack.push({ v: ta.value, s: 0, e: 0 }); st.i = st.stack.length - 1; }
  ta.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(snap, 350); });
  ta.addEventListener("keydown", (e) => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "z" && !e.shiftKey) { e.preventDefault(); e.stopImmediatePropagation(); go(-1); }
    else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); e.stopImmediatePropagation(); go(1); }
  }, true);
  ta.undoSnap = snap;                                 // call before a change made by code, so it is its own step
  return ta;
}
// a small code editor: coloured Python behind a transparent text area
function codeEditor(value, onChange, numbers, undoKey, maxH) {     // numbers: line numbers on the left
  const box = el("div", "cedit" + (numbers ? " nums" : "")), pre = el("pre", "cedit-hl"), ta = el("textarea", "cedit-ta");
  const gut = el("div", "cedit-gut"), area = el("div", "cedit-area");
  ta.spellcheck = false; ta.wrap = "off"; ta.value = value;
  const paint = () => {
    pre.innerHTML = pyHighlight(ta.value) + "\n";
    const n = ta.value.split("\n").length; ta.style.height = Math.min(maxH || 560, Math.max(maxH ? 58 : 80, n * 19 + 16)) + "px";   // tall enough for the whole template
    pre.style.height = ta.style.height;
    if (numbers) { gut.textContent = Array.from({ length: n }, (_, k) => k + 1).join("\n"); gut.style.height = ta.style.height; gut.scrollTop = ta.scrollTop; }
  };
  ta.addEventListener("input", paint);
  codeUndo(ta, undoKey, paint);
  ta.addEventListener("scroll", () => { pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; gut.scrollTop = ta.scrollTop; });
  ta.addEventListener("change", () => onChange(ta.value));
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Tab") { e.preventDefault(); ta.undoSnap(); const a = ta.selectionStart; ta.setRangeText("    ", a, ta.selectionEnd, "end"); paint(); ta.undoSnap(); }
    if (e.key === "Enter" && e.ctrlKey) { e.preventDefault(); onChange(ta.value); }
  });
  if (numbers) { area.append(pre, ta); box.append(gut, area); } else box.append(pre, ta);
  setTimeout(paint, 0);
  return box;
}
function filterCodeEl(type, p, label, full) {         // the code, copyable (click)
  const code = filterCode(type, p, label), box = el(full ? "pre" : "div", full ? "flt-code full" : "flt-code", full ? code : code.split("\n").pop());
  box.title = (full ? "" : code + "\n\n") + "Click to copy";
  box.onclick = (e) => { e.stopPropagation(); navigator.clipboard.writeText(code).then(() => status("Copied: " + code.split("\n").pop(), "ok")).catch(() => {}); };
  return box;
}
function blockForm(type, p, onChange) {           // the settings of an app stage (blocks.py params) as real controls
  const T = CHM.lib && (CHM.lib.blocks || []).find((b) => b.id === type), box = el("div", "blk-form");
  if (!T) { box.appendChild(el("div", "vsf-doc", "Loading…")); chainLibrary().then(() => vsgChanged()).catch(() => {}); return box; }
  const shown = (q) => { if (!q.show) return true; const m = /^(\w+)([=!])(.*)$/.exec(q.show); if (!m) return true;
    const dq = T.params.find((x) => x.key === m[1]); const v = String(p[m[1]] ?? (dq ? dq.default : "")); const hit = v === m[3] || m[3].split("|").includes(v); return m[2] === "=" ? hit : !hit; };
  for (const q of T.params) {
    if (!shown(q)) continue;
    const v = p[q.key] ?? q.default, row = el("div", "field"), lab = el("label", null, q.label); if (q.tip) lab.title = q.tip;
    let inp;
    if (q.kind === "choice") {
      if ((q.options || []).length <= 3) {
        inp = el("div", "seg"); for (const [k2, t] of q.options) { const b = el("button", v === k2 ? "on" : "", t); b.onclick = () => { p[q.key] = k2; onChange(); }; inp.appendChild(b); }
      } else { inp = el("select"); for (const [k2, t] of q.options || []) { const o = el("option", null, t); o.value = k2; inp.appendChild(o); } inp.value = v; inp.onchange = () => { p[q.key] = inp.value; onChange(); }; }
    } else if (q.kind === "bool") { inp = el("input"); inp.type = "checkbox"; inp.checked = !!v; inp.onchange = () => { p[q.key] = inp.checked; onChange(); }; }
    else if (q.kind === "code") { inp = el("textarea", "vsf-code"); inp.rows = 6; inp.value = v; codeUndo(inp, null); inp.onchange = () => { p[q.key] = inp.value; onChange(); }; }
    else { inp = el("input"); inp.type = "number"; inp.value = v; if (q.min != null) inp.min = q.min; if (q.max != null) inp.max = q.max; if (q.step != null) inp.step = q.step;
           inp.onchange = () => { const n = parseFloat(inp.value); if (!isNaN(n)) { p[q.key] = q.kind === "int" ? Math.round(n) : n; onChange(); } }; }
    row.append(lab, inp); box.appendChild(row);
  }
  if (!T.params.length) box.appendChild(el("div", "vsf-doc", "No settings."));
  return box;
}
function vsfBrowserClose() {
  if (POP.w && !POP.w.closed) { const w = POP.w; POP.w = null; const dl = w.document.getElementById("vsfDlg"); if (dl) { document.body.appendChild(dl); dl.classList.remove("popped"); } try { w.close(); } catch { /* gone */ } const pb = $("vsfDlgPop"); if (pb) { pb.textContent = "⧉"; } }
  $("vsfDlg").classList.add("hidden"); VSFB.onAdd = null; PICK.only = null; VSFB.replace = null; PICK.host = null;
  const fresh = VSFB.fresh; VSFB.fresh = null;             // a group made just for this and nothing added: gone again
  if (fresh) {
    const g = S.vs_groups.find((x) => x.id === fresh);
    if (g && !g.filters.length) { S.vs_groups = S.vs_groups.filter((x) => x !== g); vsgChanged(); }
  }
}
async function vsfBrowser(g, onAdd, opts = {}) {
  const pf = VSFB.fresh && S.vs_groups.find((x) => x.id === VSFB.fresh);           // a fresh group of an earlier opening that got nothing: gone
  if (pf && !pf.filters.length && !(g && g.id === pf.id)) { S.vs_groups = S.vs_groups.filter((x) => x !== pf); vsgChanged(); }
  VSFB.g = g; VSFB.sel = null; VSFB.onAdd = onAdd || null; VSFB.fresh = opts.fresh && g ? g.id : null; VSFB.replace = opts.replace || null; VSFB.newEach = !!opts.fresh;
  PICK.only = opts.only || null; PICK.added = 0; PICK.host = null;
  if (typeof ML !== "undefined") { ML.view = "all"; ML.checked.clear(); ML.tab = "overview"; ML.newGroup = false; ML.statusKey = ""; }
  PICK.sel = null; PICK.grp = null; PICK.newGroup = false; PICK.newGroupFor = null; PICK.cat = PICK.only || opts.cat || "suggest"; VSFB.cat = PICK.cat;
  $("vsfDlgFor").textContent = opts.where || (g ? "→ " + vsfWhere(g) : "");
  pickTabsUi();
  $("vsfDlg").classList.remove("hidden");
  if (!$("vsfDlg").classList.contains("popped")) libApplyGeom();
  $("vsfDlgSearch").value = ""; $("vsfDlgSearch").focus();
  pickBuild(); pickRender();
  try {
    if (PICK.only === "ai" && !VSF_LIB) { await vsfAiFirst(); pickBuild(); pickRender(); }     // the models show first
    await Promise.all([vsfLibrary(), chainLibrary()]); pickBuild();
    if (VSFB.replace) {                                                            // open on the item being replaced
      const gg = S.vs_groups.find((x) => x.id === VSFB.replace.gid), cur = gg && gg.filters[VSFB.replace.i], m = cur && vsfReplaceMatch(cur);
      if (m) { PICK.sel = m; VSFB.sel = m; PICK.cat = PICK.only || pickTask(m); VSFB.cat = PICK.cat; }
    }
    pickRender();
    const sc = $("vsfDlgRows").querySelector(".pk-item.open"); if (sc) sc.scrollIntoView({ block: "center" });
  }
  catch { $("vsfDlgRows").textContent = "The filter list could not be loaded (see the log)."; }
}
function vsfBrowserRender() { pickBuild(); pickRender(); }        // the AI / your-filters bars call this after changes
function pickMove(d) {
  const rows = $$("#vsfDlgRows .pk-row");
  if (!rows.length) return;
  let i = rows.findIndex((r) => r.classList.contains("hi"));
  i = Math.max(0, Math.min(rows.length - 1, i < 0 ? (d > 0 ? 0 : rows.length - 1) : i + d));
  rows.forEach((r, k) => r.classList.toggle("hi", k === i)); rows[i].scrollIntoView({ block: "nearest" });
}
function pickEnter() {                                  // Enter: adds the highlighted row (or the top match of a search)
  const hi = $("vsfDlgRows").querySelector(".pk-row.hi") || (pickWords().length ? $("vsfDlgRows").querySelector(".pk-row:not(.pk-special)") : null);
  const b = hi && hi.querySelector(".pk-add"); if (b) b.click();
}
// the tabs: Filters | Models (the model tab is the model library of modellib.js)
function pickTabsUi() {
  const ai = PICK.only === "ai", rep = !!VSFB.replace;
  for (const b of $$("#pickTabs button")) b.classList.toggle("on", (b.dataset.tab === "models") === ai);
  $("pickTabs").classList.toggle("hidden", rep); $("pickTitle").classList.toggle("hidden", !rep);
  $("pickTitle").textContent = ai ? "Replace with another model" : "Replace with another filter";
  $("pickManage").classList.toggle("hidden", !ai);
  $("vsfDlgSearch").placeholder = ai ? "Search your models by name, scale or group…" : "Search: denoise, dehalo, deband, IVTC, sharpen, mask…";
}
async function pickTab(only) {
  if ((PICK.only || null) === only) return;
  PICK.only = only; PICK.sel = null; PICK.host = null; PICK.grp = null; PICK.cat = only ? "ai" : "suggest";
  $("vsfDlgSearch").value = ""; $("vsfDlgRows").scrollTop = 0;
  pickTabsUi(); pickBuild(); pickRender(); $("vsfDlgSearch").focus();
  if (!only && (!VSF_LIB || VSF_PARTIAL)) { await Promise.all([vsfLibrary(), chainLibrary()]); pickBuild(); pickRender(); }
}
function pickManageMenu(anchor) {                       // where the models come from: folders and files
  const short = (p) => p.split(/[\\/]/).filter(Boolean).slice(-2).join("/");
  const items = [
    ["Add a model folder…", async () => { const d = await window.api.openFolder("Folder with your ONNX models (.onnx)"); if (d && !S.ai_dirs.includes(d)) { S.ai_dirs = [...S.ai_dirs, d]; vsfAiReload(); } }],
    ["Add model files…", async () => { const fs = await window.api.openModel(); const add = (fs || []).filter((f) => !S.ai_files.includes(f)); if (add.length) { S.ai_files = [...S.ai_files, ...add]; vsfAiReload(); } }],
  ];
  if ((S.ai_hidden || []).length) items.push([`Show ${S.ai_hidden.length} removed model${S.ai_hidden.length > 1 ? "s" : ""} again`, () => { S.ai_hidden = []; vsfAiReload(); }]);
  for (const p of S.ai_dirs || []) items.push([`Stop using folder ${short(p)}`, () => { S.ai_dirs = S.ai_dirs.filter((q) => q !== p); vsfAiReload(); }, true]);
  for (const p of S.ai_files || []) items.push([`Stop using file ${short(p)}`, () => { S.ai_files = S.ai_files.filter((q) => q !== p); vsfAiReload(); }, true]);
  vkMenu(anchor, items);
}
document.addEventListener("DOMContentLoaded", () => {
  $("vsfDlgClose").onclick = vsfBrowserClose; $("pickDone").onclick = vsfBrowserClose;
  for (const b of $$("#pickTabs button")) b.onclick = () => pickTab(b.dataset.tab === "models" ? "ai" : null);
  $("pickManage").onclick = () => pickManageMenu($("pickManage"));
  libInit();
  $("vsfDlgSearch").oninput = () => { PICK.sel = null; pickRender(); };
  $("vsfDlgSearch").onkeydown = (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); pickMove(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); pickMove(-1); }
    else if (e.key === "Enter") { e.preventDefault(); pickEnter(); }
  };
  $("vsfDlg").addEventListener("keydown", (e) => { if (e.key === "Escape" && !e.defaultPrevented) vsfBrowserClose(); });
  window.addEventListener("beforeunload", () => { if (POP.w && !POP.w.closed) POP.w.close(); });
  window.addEventListener("resize", () => { if (!$("vsfDlg").classList.contains("hidden") && !$("vsfDlg").classList.contains("popped")) libApplyGeom(true); });
});
// ---- the library as a window of its own: a floating panel (drag the title bar, resize from any edge or corner; place and size are
// remembered) that can be popped out into a real window and moved anywhere, also outside the app. It closes only with its X.
function libGeom() { return pickStore("libGeom", null); }
function libApplyGeom(keep) {
  const d = $("vsfDlg").querySelector(".pick-dlg"), W = window.innerWidth, H = window.innerHeight;
  let g = (keep && d._g) || libGeom() || { w: Math.min(1360, W * 0.96), h: H * 0.86, x: 0, y: 0, auto: true };
  g = { ...g, w: Math.max(760, Math.min(g.w, W)), h: Math.max(420, Math.min(g.h, H)) };
  if (g.auto) { g.x = (W - g.w) / 2; g.y = Math.max(8, (H - g.h) / 2); }
  g.x = Math.max(0, Math.min(g.x, W - g.w)); g.y = Math.max(0, Math.min(g.y, H - g.h));          // always fully inside the app window (a half-hidden panel lost its title bar and the search box)
  d._g = g; d.style.left = g.x + "px"; d.style.top = g.y + "px"; d.style.width = g.w + "px"; d.style.height = g.h + "px"; d.style.maxHeight = "none";
}
function libSaveGeom() { const d = $("vsfDlg").querySelector(".pick-dlg"); if (d._g) pickSave("libGeom", { ...d._g, auto: false }); }
function libInit() {
  const dlg = $("vsfDlg"), d = dlg.querySelector(".pick-dlg"), bar = dlg.querySelector(".pick-top-bar");
  bar.addEventListener("pointerdown", (e) => {                   // drag the panel by its title bar
    if (e.target.closest("button, input") || dlg.classList.contains("popped")) return;
    const g0 = { ...d._g }, sx = e.clientX, sy = e.clientY; bar.setPointerCapture(e.pointerId);
    const mv = (ev) => { d._g = { ...g0, x: g0.x + ev.clientX - sx, y: g0.y + ev.clientY - sy, auto: false }; libApplyGeom(true); };
    const up = () => { bar.removeEventListener("pointermove", mv); bar.removeEventListener("pointerup", up); libSaveGeom(); };
    bar.addEventListener("pointermove", mv); bar.addEventListener("pointerup", up);
  });
  bar.addEventListener("dblclick", (e) => {                       // double-click the title bar: back to the centred default size
    if (e.target.closest("button, input") || dlg.classList.contains("popped")) return;
    pickSave("libGeom", null); d._g = null; libApplyGeom();
  });
  for (const side of ["n", "s", "e", "w", "ne", "nw", "se", "sw"]) {             // resize from any edge or corner
    const h = el("div", "lib-handle " + side); d.appendChild(h);
    h.addEventListener("pointerdown", (e) => {
      e.preventDefault(); const g0 = { ...d._g }, sx = e.clientX, sy = e.clientY; h.setPointerCapture(e.pointerId);
      const mv = (ev) => {
        const dx = ev.clientX - sx, dy = ev.clientY - sy; let { x, y, w, h: hh } = g0;
        if (side.includes("e")) w = g0.w + dx;
        if (side.includes("s")) hh = g0.h + dy;
        if (side.includes("w")) { w = Math.max(760, g0.w - dx); x = g0.x + g0.w - w; }
        if (side.includes("n")) { hh = Math.max(420, g0.h - dy); y = g0.y + g0.h - hh; }
        d._g = { x, y, w, h: hh, auto: false }; libApplyGeom(true);
      };
      const up = () => { h.removeEventListener("pointermove", mv); h.removeEventListener("pointerup", up); libSaveGeom(); };
      h.addEventListener("pointermove", mv); h.addEventListener("pointerup", up);
    });
  }
  $("vsfDlgPop").onclick = () => (dlg.classList.contains("popped") ? libDock(true) : libPopOut());
}
function libPopOut() {                                            // move the library into a real window of its own
  const dlg = $("vsfDlg");
  const w = window.open("about:blank", "evaLibrary", "popup=yes,width=1240,height=800");
  if (!w) { status("The library window could not be opened.", "err"); return; }
  const doc = w.document; doc.title = $("pickTitle").textContent + " - EVA toolkit";
  for (const l of document.querySelectorAll('link[rel="stylesheet"]')) { const c = doc.createElement("link"); c.rel = "stylesheet"; c.href = new URL(l.getAttribute("href"), document.baseURI).href; doc.head.appendChild(c); }
  doc.body.className = document.body.className; doc.body.style.margin = "0"; doc.body.style.background = "#15171c";
  doc.body.appendChild(dlg); dlg.classList.add("popped"); POP.w = w;
  $("vsfDlgPop").textContent = "⇲"; $("vsfDlgPop").title = "Bring it back into the app window";
  w.addEventListener("pagehide", () => { if (POP.w === w) libDock(false); });                 // closed from its own title bar: the library goes with it
  w.focus();
}
function libDock(keepOpen) {                                      // back into the app window
  const dlg = document.getElementById("vsfDlg") || (POP.w && !POP.w.closed ? POP.w.document.getElementById("vsfDlg") : null);
  const w = POP.w; POP.w = null;
  if (dlg) { document.body.appendChild(dlg); dlg.classList.remove("popped"); }
  const b = document.getElementById("vsfDlgPop"); if (b) { b.textContent = "⧉"; b.title = "Pop out into a window of its own (drag it anywhere, also outside the app)"; }
  if (w && !w.closed) { try { w.close(); } catch { /* gone */ } }
  if (keepOpen) { libApplyGeom(); pickRender(); } else vsfBrowserClose();
}
