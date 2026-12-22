// EVA toolkit - the model library (the Models tab of the Add window). Drop model files or a folder in; every file is checked by itself (engine:
// anymodel.py) and its row says in plain words whether it works here. ▸ opens one panel: what the model is, the few choices there are, Test on
// this frame, Build engine. The TensorRT command and the built engines are behind a link there.
// It runs inside the window of picker.js (PICK.only === "ai": pickRender / pickSide hand over to mlRender / mlSide) and reuses
// the model pieces there: aiGroupSection, pickEngines (the built engines), aiResolve / aiAuto (which file a model uses).
const ML = { view: "all", sort: "name", ready: false, scales: new Set(), checked: new Set(), more: "", status: {}, statusKey: "", newGroup: false, checks: {}, busy: "", test: {}, opts: {}, names: {}, weak: false };
const mlTrt = (c) => (!S.backend || S.backend === "tensorrt") && !(c && c.kind === "torchscript");       // TensorRT builds it (a TorchScript file runs on PyTorch only)
const ML_EXT = /\.(onnx|pth|safetensors|pt|ckpt|engine)$/i;
const mlRecent = () => pickStore("mlRecent", []);
function mlTouch(name) { pickSave("mlRecent", [name, ...mlRecent().filter((x) => x !== name)].slice(0, 20)); }
const mlItems = () => PICK.items.filter((f) => f.kind === "ai");
const mlSize = () => (S.info ? `${S.info.width}x${S.info.height}` : "720x480");

// ---- engine status of every model (one request; refreshed when the picture size or the model list changes)
async function mlLoadStatus(items) {
  const paths = items.map((f) => aiResolve(f)).filter((v) => mlCheck(v)).map((v) => v.path), engines = {};
  for (const p of paths) if (PICK.eng[p]) engines[p] = PICK.eng[p];
  const key = paths.join("|") + "@" + mlSize() + JSON.stringify(engines) + S.backend;
  if (!paths.length || key === ML.statusKey) return;
  ML.statusKey = key;
  const w = S.info ? S.info.width : 720, h = S.info ? S.info.height : 480;
  try { const r = await rpc("ai_engine_status", { paths, w, h, engines }); if (key !== ML.statusKey) return; Object.assign(ML.status, r.status || {}); Object.assign(ML.names, r.names || {}); } catch { ML.statusKey = ""; return; }
  if (PICK.only === "ai") { mlBadges(); if (PICK.sel && !ML.more) mlSide(); }
}
// ---- the check of every file (once per file, one after another; the answers are kept by the engine)
const mlCheck = (v) => v.check || ML.checks[v.path] || null;
async function mlCheckAll() {
  if (ML.busy) return;
  const next = () => { const f = [...mlShown(), ...mlItems()].find((x) => !mlCheck(aiResolve(x))); return f && aiResolve(f); };
  let v, n = 0;
  while (PICK.only === "ai" && (v = next())) {
    ML.busy = v.path;
    try { ML.checks[v.path] = (await rpc("ai_model_check", { path: v.path })).check; }
    catch { ML.checks[v.path] = { problem: "The file can't be checked.", hint: "See the log.", words: "AI model" }; }
    const c = ML.checks[v.path]; n++;
    for (const f of mlItems()) for (const x of f.variants || []) if (x.path === v.path) { x.check = c; if (c.scale) f.scale = c.scale; }
    mlRowAgain(v.pickId);
  }
  ML.busy = "";
  if (n && PICK.only === "ai") mlLoadStatus(mlItems());
}
const mlUsed = (s) => (s && s.used && (s.used.backend || "tensorrt") === (S.backend || "tensorrt") ? s.used : null);       // what it last ran on, with the backend chosen now
const mlSee = (q) => { const x = PICK.host && PICK.host.querySelector(q); if (x) x.scrollIntoView({ block: "nearest" }); };
function mlVerdict(f) {                              // what the row says: [text, colour class, tooltip]
  const v = aiResolve(f), c = mlCheck(v), s = ML.status[v.path];
  if (!c) return ["Checking…", "none", "A small test picture is run through the model (once per file)"];
  if (c.problem) return ["Can't be used here", "bad", `${c.problem} ${c.hint || ""}`];
  if (PICK.building && PICK.building.path === v.path) return ["Building…", "part", "Its TensorRT engine is being built"];
  if (c.note) return ["Not sure, test it", "part", c.note];
  const u = mlUsed(s), on = u && u.on, slow = u && u.why;
  if (slow && on && !/^TensorRT/.test(on)) return [/processor/.test(on) ? "Works, very slow" : "Works, no TensorRT", "part", `Runs on ${on}. TensorRT can't build it: ${u.why}`];
  if (!mlTrt(c)) return ["Works", "ok", `Runs on ${on || (S.backend === "directml" && /onnx$/i.test(v.path) ? "DirectML" : "PyTorch")}`];
  if (s && s.fits) return ["Engine ready", "ok", `No waiting: the ${mlEngineName(s)}engine for this video is built`];
  return ["Works, not built yet", "none", "The first time it runs, TensorRT builds its engine (once, up to a few minutes)" + (s && s.n ? `. ${s.n} engine${s.n > 1 ? "s are" : " is"} built for other picture sizes` : "")];
}
const mlEngineName = (s) => { const n = ML.names[s.option] || (s.precision || "").toUpperCase(); return n ? n + " " : ""; };      // the option (or the precision) of the engine that is used
const mlOff = (u) => (u && (u.off || u.fp32)) || 0;       // FP16 changed the picture by so many levels on its first run, so another option took over
function mlBadgeEl(f) { const [t, c, tip] = mlVerdict(f), b = el("span", "ml-eng " + c, t); b.title = tip; return b; }
function mlBadges() {                                // only the verdicts (the rows stay as they are, so nothing jumps)
  for (const row of $$("#vsfDlgRows .pk-row")) {
    const f = PICK.items.find((x) => x.pickId === row.dataset.id), old = row.querySelector(".ml-eng");
    if (f && old) old.replaceWith(mlBadgeEl(f));
  }
}
function mlRowAgain(id) {                            // one row drawn again (its check came in)
  const row = [...$$("#vsfDlgRows .pk-row")].find((r) => r.dataset.id === id), f = PICK.items.find((x) => x.pickId === id);
  if (!row || !f) return;
  const open = row.closest(".pk-item").classList.contains("open");
  row.closest(".pk-item").replaceWith(mlRow(f, pickStore("pickFav", [])));
  if (open) mlSide();
}
// ---- the choices of a model (kept: they are used every time the model is added)
function mlSet(path, change) {
  const e = { ...(PICK.eng[path] || {}), ...change };
  for (const k of Object.keys(e)) if (e[k] === undefined || (k === "range" && e[k] === "auto") || (k === "big" && e[k] === "auto") || (k === "bgr" && !e[k])) delete e[k];
  if (Object.keys(e).length) PICK.eng[path] = e; else delete PICK.eng[path];
  mlKeep(); ML.statusKey = ""; delete ML.test[path];
  mlSide(); mlLoadStatus(mlItems());
}
function mlKeep() { pickSave("mlEng", PICK.eng); pickSave("mlSrc", PICK.src); }

// ---- the list: search, view, scale, engine filter, sort
function mlShown() {
  const words = pickWords(), fav = pickStore("pickFav", []), rec = mlRecent();
  let list = mlItems().filter((f) => {
    if (words.length) {
      const t = `${f.name} ${f.fmts || ""} ${aiGroupsOf(f).map((g) => g.name).join(" ")} ${f.scale ? f.scale + "x" : ""}`.toLowerCase();
      if (!words.every((w) => t.includes(w))) return false;
    }
    if (ML.view === "fav" && !fav.includes(f.pickId)) return false;
    if (ML.view === "recent" && !rec.includes(f.name)) return false;
    if (ML.view.startsWith("g:") && !aiInGroup(ML.view.slice(2), f)) return false;
    if (ML.scales.size && !ML.scales.has(f.scale || 0)) return false;
    if (ML.ready) { if (mlVerdict(f)[1] !== "ok") return false; }
    return true;
  });
  const ready = (f) => ({ ok: 0, none: 1, part: 2, bad: 3 }[mlVerdict(f)[1]]);
  const by = { name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }), scale: (a, b) => (a.scale || 0) - (b.scale || 0) || a.name.localeCompare(b.name),
               recent: (a, b) => { const r = rec; const ia = r.indexOf(a.name), ib = r.indexOf(b.name); return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.name.localeCompare(b.name); },
               engine: (a, b) => ready(a) - ready(b) || a.name.localeCompare(b.name) };
  return list.sort(by[ML.sort] || by.name);
}

// ---- the left column
function mlNav(nav) {
  const items = mlItems(), fav = pickStore("pickFav", []), rec = mlRecent();
  const sec = (t) => nav.appendChild(el("div", "pick-sec", t));
  const row = (key, label, n, icon) => {
    const b = el("button", "pick-cat" + (ML.view === key ? " on" : ""));
    b.append(el("i", null, icon), el("span", null, label), el("small", null, String(n)));
    b.onclick = () => { ML.view = ML.view === key && key !== "all" ? "all" : key; pickRender(); };
    nav.appendChild(b); return b;
  };
  sec("Library");
  row("all", "All models", items.length, "✦");
  row("fav", "Favorites", items.filter((f) => fav.includes(f.pickId)).length, "★");
  row("recent", "Recently used", items.filter((f) => rec.includes(f.name)).length, "◷");
  sec("Groups");
  for (const g of aiGroups()) {
    const b = row("g:" + g.id, g.name, g.models.filter((m) => items.some((f) => f.name === m)).length, "▤");
    const x = el("span", "pick-gx", "✕"); x.title = "Delete this group (the models stay in the library)";
    x.onclick = (e) => { e.stopPropagation(); if (!confirm(`Delete the group "${g.name}"? The models stay in the library.`)) return; S.ai_groups = aiGroups().filter((q) => q !== g); if (ML.view === "g:" + g.id) ML.view = "all"; saveSettings(); pickRender(); };
    b.appendChild(x);
    b.title = "Show only this group's models - or drop models on it";
    b.ondragover = (e) => { if ((e.dataTransfer.types || []).includes("text/plain")) { e.preventDefault(); b.classList.add("drop"); } };
    b.ondragleave = () => b.classList.remove("drop");
    b.ondrop = (e) => {
      e.preventDefault(); b.classList.remove("drop");
      const t = e.dataTransfer.getData("text/plain"); if (!t.startsWith("ml:")) return;
      const names = t.slice(3).split("|").filter(Boolean); let n = 0;
      for (const m of names) if (!g.models.includes(m)) { g.models.push(m); n++; }
      saveSettings(); pickRender(); status(`${n} model${n === 1 ? "" : "s"} added to "${g.name}".`, "ok");
    };
  }
  if (ML.newGroup) nav.appendChild(aiNameInput("Group name, Enter", (v) => {
    ML.newGroup = false; const g = aiGroupAdd(v), more = ML.pendingAdd || []; ML.pendingAdd = null;
    if (g) { for (const m of more) if (!g.models.includes(m)) g.models.push(m); saveSettings(); if (more.length) ML.view = "g:" + g.id; }
    pickRender();
  }));
  else { const add = el("button", "pick-gadd", "+ Create a model group"); add.onclick = () => { ML.newGroup = true; pickRender(); }; nav.appendChild(add); }
  const scales = [...new Set(items.map((f) => f.scale || 0))].filter(Boolean).sort((a, b) => a - b);
  if (scales.length > 1) {
    sec("Scale");
    const chips = el("div", "ml-chips");
    for (const sc of scales) {
      const b = el("button", ML.scales.has(sc) ? "on" : "", `${sc}x`);
      b.onclick = () => { ML.scales.has(sc) ? ML.scales.delete(sc) : ML.scales.add(sc); pickRender(); };
      chips.appendChild(b);
    }
    nav.appendChild(chips);
  }
}

// ---- the list
function mlToolbar(list) {
  const bar = el("div", "ml-bar");
  const sort = el("select"); sort.title = "Sort the list";
  for (const [k, t] of [["name", "Sort: name"], ["scale", "Sort: scale"], ["recent", "Sort: recently used"], ["engine", "Sort: ready first"]]) sort.append(new Option(t, k));
  sort.value = ML.sort; sort.onchange = () => { ML.sort = sort.value; pickRender(); };
  const rd = el("button", "ml-chip" + (ML.ready ? " on" : ""), "Ready now"); rd.title = "Only the models that run on this video without waiting";
  rd.onclick = () => { ML.ready = !ML.ready; pickRender(); };
  bar.append(sort, rd, el("span", "push"), el("span", "dim ml-count", `${list.length} model${list.length === 1 ? "" : "s"}`));
  return bar;
}
function mlDropBar() {                               // where models come in: drop, or choose
  const d = el("div", "ml-drop"), t = el("div", "ml-drop-t");
  t.append(el("b", null, "Drop model files or a folder here"), el("span", "dim", ".onnx  .pth  .safetensors  .pt  .ckpt"));
  const a = el("button", null, "Add files…"), b = el("button", null, "Add a folder…");
  a.onclick = async () => mlTake(await window.api.openModel(), []);
  b.onclick = async () => { const p = await window.api.openFolder("Folder with your AI models"); if (p) mlTake([], [p]); };
  d.append(t, el("span", "push"), a, b);
  return d;
}
async function mlTake(files, dirs) {                 // new files / folders: into the library, shown, the first one opened
  files = (files || []).filter(Boolean); dirs = (dirs || []).filter(Boolean);
  const ok = files.filter((f) => ML_EXT.test(f)), bad = files.length - ok.length;
  if (!ok.length && !dirs.length) { if (bad) status("That is not a model file (.onnx, .pth, .safetensors, .pt, .ckpt).", "err"); return; }
  const same = (a, b) => a.toLowerCase() === b.toLowerCase(), had = new Set(mlItems().flatMap((f) => (f.variants || []).map((v) => v.path.toLowerCase())));
  S.ai_hidden = (S.ai_hidden || []).filter((p) => !ok.some((f) => same(f, p)) && !dirs.some((d) => p.toLowerCase().startsWith(d.toLowerCase())));
  S.ai_dirs = [...(S.ai_dirs || []), ...dirs.filter((d) => !(S.ai_dirs || []).some((x) => same(x, d)))];
  S.ai_files = [...(S.ai_files || []), ...ok.filter((f) => !had.has(f.toLowerCase()) && !(S.ai_files || []).some((x) => same(x, f)))];
  ML.view = "all"; ML.ready = false; ML.scales.clear(); $("vsfDlgSearch").value = "";
  await vsfAiReload();
  const inNew = (v) => ok.some((f) => same(f, v.path)) || (!had.has(v.path.toLowerCase()) && dirs.some((d) => v.path.toLowerCase().startsWith(d.toLowerCase())));
  const got = mlItems().filter((f) => (f.variants || []).some(inNew));
  if (!got.length && dirs.length && mlItems().some((f) => (f.variants || []).some((v) => dirs.some((d) => v.path.toLowerCase().startsWith(d.toLowerCase()))))) { status("That folder is already in the library.", "ok"); return; }
  if (!got.length) { status(dirs.length ? "No model files in that folder." : "That model could not be added.", "err"); return; }
  if (ok.length) { const v = got[0].variants.find(inNew); PICK.src[got[0].pickId] = v.path; mlKeep(); ML.more = ""; PICK.sel = got[0]; pickRender(); }
  const row = [...$$("#vsfDlgRows .pk-row")].find((r) => r.dataset.id === got[0].pickId); if (row) row.scrollIntoView({ block: "center" });
  status(`${got.length} model${got.length === 1 ? "" : "s"} in the library.` + (bad ? ` ${bad} other file${bad === 1 ? " was" : "s were"} left out.` : ""), "ok");
}
function mlDrop(e) {                                 // files dropped on the app or on the library window: true = they were models (or meant for the library)
  const its = [...(e.dataTransfer.items || [])].filter((i) => i.kind === "file"), files = [...(e.dataTransfer.files || [])];
  if (!files.length) return false;
  const lib = PICK.only === "ai" && !$("vsfDlg").classList.contains("hidden") && !!(e.target && e.target.closest && e.target.closest("#vsfDlg"));
  const one = files.map((f, k) => { const en = its[k] && its[k].webkitGetAsEntry && its[k].webkitGetAsEntry(); return { path: window.api.pathForFile(f), dir: !!(en && en.isDirectory) }; });
  if (!lib && !one.some((x) => !x.dir && ML_EXT.test(x.path))) return false;
  const go = () => mlTake(one.filter((x) => !x.dir).map((x) => x.path), one.filter((x) => x.dir).map((x) => x.path));
  if (lib) go(); else vsfBrowser(null, null, { only: "ai" }).then(go);
  return true;
}
function mlRow(f, fav) {
  const open = PICK.sel && PICK.sel.pickId === f.pickId, v = aiResolve(f), c = mlCheck(v), no = !!(c && c.problem);
  const wrap = el("div", "pk-item" + (open ? " open" : ""));
  const r = el("div", "pk-row ml" + (no ? " no" : "")); r._f = f; r.dataset.id = f.pickId; r.draggable = true;
  const star = el("button", "pk-star" + (fav.includes(f.pickId) ? " on" : ""), fav.includes(f.pickId) ? "★" : "☆"); star.title = "Favorite";
  star.onclick = (e) => { e.stopPropagation(); const v = pickStore("pickFav", []); pickSave("pickFav", v.includes(f.pickId) ? v.filter((x) => x !== f.pickId) : [...v, f.pickId]); pickRender(); };
  const t = el("div", "pk-t"), nf = (f.variants || []).length, gs = aiGroupsOf(f).map((g) => g.name);
  t.append(el("b", null, f.name), el("span", "pk-d", no ? c.problem : [c ? c.words : f.scale ? `${f.scale}x` : "", ...gs, nf > 1 ? `${nf} files` : ""].filter(Boolean).join(" · ")));
  t.title = no ? `${c.problem} ${c.hint || ""}` : v.path;
  const x = el("button", "ml-x", "✕"); x.title = "Remove from the library (the file stays on the disk)"; x.onclick = (e) => { e.stopPropagation(); aiHide(f); };
  const more = el("button", "pk-more", open ? "▾" : "▸"); more.title = "What it is, its settings, test it";
  const add = el("button", "pk-add", VSFB.replace ? "Use this" : "+ Add"); add.disabled = no;
  add.title = no ? "This model can't be used here" : "Adds the model. Without a built engine, TensorRT builds one the first time it runs (once, a few minutes)."; add.onclick = (e) => { e.stopPropagation(); pickAddRow(f, add); };
  r.append(star, t, mlBadgeEl(f), x, more, add);
  r.onclick = () => { ML.more = ""; pickToggle(f, wrap, more); };
  r.ondragstart = (e) => { e.dataTransfer.setData("text/plain", "ml:" + f.name); e.dataTransfer.effectAllowed = "copy"; };
  wrap.appendChild(r);
  if (open) { const h = el("div", "pk-x ml-side"); wrap.appendChild(h); PICK.host = h; }
  return wrap;
}
function mlRender() {
  VSFB.cat = "ai";
  const nav = $("vsfDlgCats"), list = $("vsfDlgRows"), keep = list.scrollTop;
  nav.textContent = ""; list.textContent = ""; PICK.host = null;
  if (!VSF_LIB) { list.appendChild(el("div", "pick-empty", "Loading…")); pickFoot(0); return; }
  mlNav(nav); vsfAiBar(); vsfMyBar();
  const shown = mlShown(), fav = pickStore("pickFav", []);
  mlLoadStatus(mlItems()); mlCheckAll();
  const wrap = el("div", "ml-wrap");
  wrap.append(mlDropBar(), mlToolbar(shown));
  for (const f of shown) wrap.appendChild(mlRow(f, fav));
  if (!shown.length) {
    const none = !mlItems().length;
    wrap.appendChild(el("div", "pick-empty", none ? "No models yet. Drop your model files or their folder above." : "No model matches. Change the search, the view or the filters."));
  }
  list.appendChild(wrap);
  pickFoot(shown.length);
  if (PICK.sel && !mlItems().some((f) => f.pickId === PICK.sel.pickId)) PICK.sel = null;
  else if (PICK.sel) PICK.sel = mlItems().find((f) => f.pickId === PICK.sel.pickId);       // the entry may have been rebuilt (files added / removed)
  if (PICK.sel && !PICK.host) PICK.sel = null;
  mlSide();
  list.scrollTop = keep;
}

// ---- the panel inside an open row
function mlFact(k, v, extra) { const d = el("div", "ml-fact"), r = el("span"); r.append(v); if (extra) r.append(extra); d.append(el("span", "dim", k), r); return d; }
function mlSeg(label, opts, cur, pick, tip) {
  const d = el("div", "ml-set"), l = el("label", null, label), g = el("div", "seg"); if (tip) l.title = tip;
  for (const [v, t, tt] of opts) { const b = el("button", v === cur ? "on" : "", t); if (tt) b.title = tt; b.onclick = () => pick(v); g.appendChild(b); }
  d.append(l, g); return d;
}
const ML_RANGE = { 1: "0 to 1", 255: "0 to 255", "-1": "-1 to 1" };
function mlReads(c) {
  const px = c.vsr ? `${c.frames || 5} frames, gives back the middle one` : c.ref ? "Two pictures: the current one and a second one you choose" : c.colour === "gray" ? "Brightness only; your colours are kept" : "One picture";
  return `${px}, ${c.fixed ? `always ${c.fixed[0]}×${c.fixed[1]}` : "any size"}`;
}
function mlFit(x) {
  if (!x) return "…";
  const a = `${x.in[0]}×${x.in[1]}`, b = x.out ? ` → ${x.out[0]}×${x.out[1]}` : "";
  if (x.how === "resize") return `${a}, resized to ${x.tile[0]}×${x.tile[1]}${b}`;
  return a + b + ( x.how === "tiles" ? `, in ${x.n} overlapping tiles of ${x.tile[0]}×${x.tile[1]}${x.memory ? " (graphics memory)" : ""}` : "");
}
function mlSide() {
  const side = PICK.host; if (!side) return;
  side.textContent = ""; side.className = "pk-x ml-side";
  const f = PICK.sel; if (!f) return;
  const res = aiResolve(f), c = mlCheck(res), s = ML.status[res.path] || {}, e = PICK.eng[res.path] || {};
  const link = (t, fn, tip) => { const b = el("button", "link", t); b.onclick = fn; if (tip) b.title = tip; return b; };
  // which file
  let file = document.createTextNode(res.file + (res.mb ? ` · ${res.mb} MB` : ""));
  if ((f.variants || []).length > 1) {
    file = el("select", "ml-file");
    for (const v of f.variants) file.append(new Option(`${v.file} · ${v.mb} MB${mlCheck(v) && mlCheck(v).problem ? " (can't be used)" : ""}`, v.path));
    file.value = res.path; file.onchange = () => { PICK.src[f.pickId] = file.value; mlKeep(); ML.statusKey = ""; ML.more = ""; mlRowAgain(f.pickId); mlLoadStatus(mlItems()); mlCheckAll(); };
  }
  side.appendChild(mlFact("File", file));
  if (!c) side.appendChild(el("div", "dim", "Checking: a small test picture goes through the model…"));
  else if (c.problem) {
    side.append(mlFact("Problem", c.problem), mlFact("What to do", c.hint || "Use another version of the model."));
  } else {
    const trt = mlTrt(c), u = mlUsed(s), off = u && u.why && !/^TensorRT/.test(u.on || "");
    side.append(mlFact("Reads", mlReads(c)));
    if (c.level) side.appendChild(mlFact("Setting", `${c.level.label}: a slider on the model's card, starts at ${c.level.default}`));
    if (c.ref) side.appendChild(mlFact("Setting", "Second picture: chosen on the model's card"));
    side.append(mlFact("Runs on", off ? `${u.on}. TensorRT can't build it: ${u.why}` : trt ? (s.fits ? `TensorRT, ${mlEngineName(s)}engine ready` + (mlOff(u) && !e.precision && !e.args ? `. FP16 would change this model's picture by ${mlOff(u)} levels` : "") : "TensorRT; the engine is built the first time (once, up to a few minutes)") : (u && u.on) || (S.backend === "directml" && /onnx$/i.test(res.path) ? "DirectML" : "PyTorch")),
                mlFact("This video", mlFit(s.fit)));
    if (c.note) side.appendChild(el("div", "vsf-warn", c.note));
    if (c.kind !== "dual") {
      if (c.kind !== "torchscript") side.appendChild(S.backend === "directml" ? mlHalf(res, e) : mlOptions(res));
      if (!c.u8) side.appendChild(mlSeg("Picture values", [["auto", `Found: ${ML_RANGE[c.range] || "0 to 1"}`], ...Object.keys(ML_RANGE).filter((k) => k !== c.range).sort().map((k) => [k, ML_RANGE[k]])], e.range && e.range !== c.range ? e.range : "auto",
        (v) => mlSet(res.path, { range: v }), "Change it only when the test picture comes out black, white or washed out"));
      if (c.colour !== "gray") side.appendChild(mlSeg("Colour order", [["", "RGB"], ["1", "BGR"]], e.bgr ? "1" : "", (v) => mlSet(res.path, { bgr: !!v }), "Change it only when red and blue are swapped in the test"));
      if (c.fixed) side.appendChild(mlSeg("Large pictures", [["auto", "Automatic", "Tiles when the picture is bigger than the model's size, else resized to it"], ["tile", "Tiles"], ["resize", "Resize to fit"]], e.big || "auto", (v) => mlSet(res.path, { big: v })));
    }
    // test and build
    const B = PICK.building, mine = B && B.path === res.path, acts = el("div", "pe-acts"), T = ML.test[res.path];
    const test = el("button", null, T && T.busy ? "Testing…" : "Test on this frame"); test.disabled = !S.info || !!B || !!(T && T.busy);
    test.title = S.info ? "Runs the model once on the frame you see (without an engine it is built first)" : "Open a video first"; test.onclick = () => mlTest(f, res);
    acts.appendChild(test);
    if (trt) {
      const b = el("button", null, s.fits ? "Build engine again" : "Build engine now"); b.disabled = !!B;
      b.title = "Builds the TensorRT engine for this video's picture size now, so nothing waits later (once, up to a few minutes)";
      b.onclick = () => pickEngineChosen(res, PICK.eng[res.path], true, mlAfterBuild, true); acts.appendChild(b);
      if (c.kind !== "dual" || !c.engine_file) { const q = el("button", null, "TensorRT command…"); q.title = "For experts: precision, size range, optimisation level, trtexec command"; q.onclick = () => vsfEnginePending(res.path, f.name, { ...e }, (e2, go) => { PICK.eng[res.path] = e2; mlKeep(); ML.statusKey = ""; if (go) pickEngineChosen(res, e2, true, mlAfterBuild, true); else { mlSide(); mlLoadStatus(mlItems()); } }); acts.appendChild(q); }
    }
    side.appendChild(acts);
    if (mine && !B.step) side.appendChild(mlBuildBar());      // (the options' own bar is in their list)
    if (T && (T.r || T.error)) side.appendChild(mlTestView(T));
  }
  const links = el("div", "ml-links"), more = (k, t) => { const b = link((ML.more === k ? "▾ " : "▸ ") + t, () => { ML.more = ML.more === k ? "" : k; mlSide(); }); links.appendChild(b); };
  if (c && !c.problem && mlTrt(c) && c.kind !== "dual") more("engines", `Built engines${s.n ? ` (${s.n})` : ""}`);
  more("groups", "Groups");
  if (window.api && window.api.showItem) links.appendChild(link("Show the file", () => window.api.showItem(res.path)));
  links.append(link("Remove from the library", () => aiHide(f), "The files and their engines stay on the disk"), link("Delete the file…", () => mlDelete(res), "Delete this file and the engines built from it from the disk"));
  side.appendChild(links);
  if (ML.more === "engines") { const host = el("div", "pick-eng"); side.appendChild(host); pickEngines(res, host); }
  if (ML.more === "groups") side.appendChild(aiGroupSection(f));
}
// ---- speed and precision: the options of a model, measured on this PC with the user's own video (engine: enginetest.py, mixes.py)
const mlNone = { fast: undefined, precision: undefined, mix: undefined, opt_level: undefined, tf32: undefined, args: undefined, shape: undefined, workspace: undefined, type: undefined, frames: undefined, sparse: undefined, tiling: undefined };
function mlHalf(res, e) {                            // DirectML has half and full precision, nothing in between
  return mlSeg("Precision", [["", "FP16"], ["fp32", "FP32", "Two to three times slower"]], e.precision === "fp32" ? "fp32" : "", (v) => mlSet(res.path, { ...mlNone, ...(v ? { precision: "fp32", opt_level: 3, tf32: false } : {}) }));
}
const mlVideo = () => (S.info ? { w: S.info.width, h: S.info.height } : { w: 720, h: 480 });
const mlAsk = (path) => ({ path, engine: PICK.eng[path] || null, ...mlVideo(), backend: S.backend, dml_device: S.dml_device ?? "" });
async function mlOptLoad(path) {
  const O = ML.opts[path] || (ML.opts[path] = {}), key = JSON.stringify(mlAsk(path));
  if (O.key === key || PICK.building) return;
  O.key = key;
  let r;
  try { r = await rpc("ai_options", mlAsk(path)); } catch { r = { error: "The options could not be read (see the log)." }; }
  if (O.key !== key) return;                          // asked again meanwhile
  O.r = r; mlOptsAgain(path);
}
function mlOptsAgain(path) {                         // only the list: nothing around it moves
  const old = PICK.host && PICK.host.querySelector(".ml-opts");
  if (old && old.dataset.path === path) old.replaceWith(mlOptions({ path }));
}
const mlLevels = (v) => (v >= 0.1 ? v.toFixed(2) : v.toFixed(3));
function mlOptions(res) {
  const path = res.path, O = ML.opts[path] || (ML.opts[path] = {}), box = el("div", "ml-opts"), r = O.r, B = PICK.building, step = B && B.path === path && B.step;
  box.dataset.path = path;
  mlOptLoad(path);
  if (!r) { box.appendChild(el("div", "dim", "Reading the model's layers…")); return box; }
  if (r.error) { box.appendChild(el("div", "vsf-warn", r.error)); return box; }
  if (!r.options.length) return box;
  const used = r.chosen || r.auto, own = r.chosen === "own", weak = r.options.filter((o) => o.weak && o.id !== r.chosen), top = Math.max(...r.options.map((o) => o.fps || 0), 1);
  const head = el("div", "ml-opt head"); head.append(el("span"), el("span", null, "Speed and precision"), el("span", null, "Speed"), el("span", null, "Off the original")); box.appendChild(head);
  head.children[2].title = "The model alone, without decoding and the other filters";
  head.children[3].title = "The difference to Exact, in steps of an 8-bit picture (0 to 255): the average, and where the worst 1 % of the values start";
  const list = el("div", "ml-opt-list"); list.setAttribute("role", "radiogroup"); list.setAttribute("aria-label", "Speed and precision"); box.appendChild(list);
  for (const o of r.options) {
    if (o.weak && o.id !== r.chosen && !ML.weak) continue;
    const on = !own && o.id === used, row = el("div", "pe-opt ml-opt" + (on ? " sel" : "")), what = el("div"), name = el("div", "ml-opt-n"), sp = el("div"), off = el("div"), now = step && step.id === o.id && step.state !== "done";
    row.setAttribute("role", "radio"); row.setAttribute("aria-checked", String(on)); row.tabIndex = 0;
    name.appendChild(el("b", null, o.name));
    if (o.id === r.suggested) { const t = el("span", "bd gpu", "Suggested"); t.title = "The fastest one that stays within 0.1 levels on average, and 0.5 for the worst 1 %"; name.appendChild(t); }
    if (on && !r.chosen) { const t = el("span", "bd", "Automatic"); t.title = "Used until you choose one"; name.appendChild(t); }
    what.append(name, el("div", "pe-s", o.what));
    if (now) sp.appendChild(el("span", "dim", step.state === "measuring" ? "Measuring…" : "Building…"));
    else if (o.fps) {
      const bar = el("div", "pe-bar"), fill = el("i"); fill.style.width = (100 * o.fps / top).toFixed(1) + "%"; bar.appendChild(fill);
      sp.append(el("span", null, `${o.fps} fps`), bar);
    } else sp.appendChild(el("span", "dim", o.error ? "Not available" : "Not measured"));
    if (o.error) { off.appendChild(el("span", "dim", o.error)); off.title = o.error; }
    else if (!now && o.id === "exact" && o.fps) off.appendChild(el("span", null, "Identical"));
    else if (!now && o.fps && o.mean == null) { const t = el("span", "dim", "Not compared"); t.title = "Exact can't run here, and it is what the others are compared with"; off.appendChild(t); }
    else if (!now && o.mean != null) off.append(el("span", null, `${mlLevels(o.mean)} levels`), el("div", "pe-s", `worst 1 %: ${mlLevels(o.worst)}`));
    row.append(el("span", "pe-r"), what, sp, off);
    const pick = () => { r.chosen = o.id; mlSet(path, { ...mlNone, ...o.settings }); };
    row.onclick = pick; row.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } };
    list.appendChild(row);
  }
  // what is chosen, and the numbers' own conditions
  const line = el("div", "ml-opt-line"), link = (t, fn, tip) => { const b = el("button", "link", t); b.onclick = fn; if (tip) b.title = tip; return b; };
  line.append(el("span", null, `Your choice: ${own ? "your own TensorRT command" : r.chosen ? ML.names[r.chosen] || r.chosen : "Automatic"}`));
  if (r.chosen) line.append(link("Back to automatic", () => { r.chosen = ""; mlSet(path, mlNone); }, "FP16 when it gives the same picture as full precision (checked once, on the first run), else the next exact option"));
  if (weak.length) line.append(link(ML.weak ? "Hide the weaker mixes" : `Show all mixes (${weak.length} more)`, () => { ML.weak = !ML.weak; mlOptsAgain(path); }, "Slower and less exact than another option in this list"));
  box.appendChild(line);
  const done = r.options.some((o) => o.fps);
  if (done && r.other_size) box.appendChild(el("div", "pe-s", `Measured at ${r.other_size.replace("x", "×")}. This video is ${r.size.replace("x", "×")}, so its speeds are different.`));
  else if (done && r.frames === 0) box.appendChild(el("div", "pe-s", "Measured on a drawing. Open a video and measure again for numbers from your own picture."));
  // a model that is in the chain already keeps the settings it was added with
  const same = (a, b) => { const t = (x) => JSON.stringify(Object.entries(x || {}).sort()); return t(a) === t(b); };
  const old = (S.vs_groups || []).flatMap((g) => g.filters || []).filter((x) => x.type === "ai" && x.p && x.p.args && x.p.args.model === path && !same(x.p.engine, PICK.eng[path]));
  if (old.length) {
    const l = el("div", "pe-s", "The chain runs this model with other settings.");
    l.appendChild(link("Use this choice there too", () => { for (const x of old) { if (PICK.eng[path]) x.p.engine = structuredClone(PICK.eng[path]); else delete x.p.engine; } vsgChanged(); mlOptsAgain(path); status("The chain uses this choice now.", "ok"); }));
    box.appendChild(l);
  }
  const acts = el("div", "pe-acts"), left = r.missing || [], some = done && !r.other_size && left.length;
  const m = el("button", null, some ? `Measure the other ${left.length}` : done && !r.other_size ? "Measure again" : "Measure all options"); m.disabled = !!B;
  m.title = "Builds each option's engine once and times it on three frames of your video: a few minutes for a model. The numbers are kept";
  m.onclick = () => mlMeasure(path, some ? left : null); acts.appendChild(m);
  const cmp = el("button", null, "Compare on this frame"); cmp.disabled = !!B || !S.info || !done || !!r.other_size;
  cmp.title = !S.info ? "Open a video first" : cmp.disabled ? "Measure the options first" : "The same place of the frame you see, through every option";
  cmp.onclick = () => mlMeasure(path, null, true); acts.appendChild(cmp);
  box.appendChild(step ? mlBuildBar() : acts);
  if (O.error) box.appendChild(el("div", "vsf-warn", O.error));
  if (O.cmp && !step) box.appendChild(mlCompare(path, O));
  return box;
}
async function mlMeasure(path, ids, compare) {
  const O = ML.opts[path], B = PICK.building = { path, frac: 0, phase: "Starting", t0: Date.now(), n: 1, compare, step: { n: 1, of: (O.r && O.r.options.length) || 1, name: "" } };
  B.timer = setInterval(pickEngineProgressUi, 1000);
  O.error = ""; O.cmp = null;
  mlSide(); mlBadges(); mlSee(".pe-build");
  try {
    const r = await rpc("ai_measure", { ...mlAsk(path), ids, compare: !!compare, ...(S.info ? { state: backendState([S.current]), episode: S.current, frame: S.frame || 0 } : {}) });
    if (r.stopped) status("Stopped. What was measured is kept.");
    else if (r.error) O.error = r.error;
    else if (compare) O.cmp = r;
    else { O.r = r; status("The options are measured.", "ok"); }
  } catch (x) { O.error = String(x.message || x); }
  clearInterval(B.timer); PICK.building = null; O.key = "";
  mlAfterBuild(); if (compare) setTimeout(() => mlSee(".ml-cmp"), 60);
}
function mlOption(m) {                               // "ai_option" events: which option is worked on, and its numbers as they come
  const B = PICK.building, O = ML.opts[m.path];
  if (!B || B.path !== m.path || !O || !O.r) return;
  B.step = { id: m.id, n: m.n, of: Math.max(m.of, m.n), name: m.name, state: m.state };
  B.frac = m.state === "building" ? 0 : m.state === "measuring" ? 0.9 : 1; B.phase = m.state === "measuring" ? "Measuring" : "Starting";
  if (m.row) { const o = O.r.options.find((x) => x.id === m.id); if (o) { for (const k of ["fps", "mean", "worst", "error"]) delete o[k]; Object.assign(o, m.row); } }
  if (!B.compare) mlOptsAgain(m.path);
  pickEngineProgressUi();
}
function mlCompare(path, O) {
  const c = O.cmp, box = el("div"), grid = el("div", "ml-cmp"), row = el("div", "ml-test-row");
  for (const x of c.rows) {
    const g = el("figure"), im = el("img"), t = el("figcaption"); im.src = "data:image/png;base64," + (O.diff ? x.diff : x.pic); im.alt = `${x.name}${O.diff ? ", difference to Exact" : ""}`;
    t.append(el("b", null, x.name), el("span", "dim", x.id === "exact" ? " the original" : ` ${mlLevels(x.off)} levels off`)); g.append(im, t); grid.appendChild(g);
  }
  const sw = el("button", "link", O.diff ? "Show the pictures" : `Show the differences, ${c.boost} times stronger`); sw.onclick = () => { O.diff = !O.diff; mlOptsAgain(path); };
  row.append(el("span", "dim", `Frame ${c.frame} · the ${c.at[2]}×${c.at[3]} part where the options differ most`), sw);
  box.append(grid, row); return box;
}
function mlAfterBuild() { ML.statusKey = ""; mlSide(); mlBadges(); mlLoadStatus(mlItems()); }
function mlBuildBar() {
  const bx = el("div", "pe-build"), top = el("div", "pe-build-top"), stop = el("button", "pe-stop", "Stop"), bar = el("div", "pe-bar big"), fill = el("i"), txt = el("div", "pe-s");
  stop.title = PICK.building.step ? "Stop (what is measured already is kept)" : "Stop the build"; stop.onclick = () => rpc("cancel", {}).catch(() => {});
  const B = PICK.building; top.append(el("b", null, B.compare ? "Comparing the options…" : B.step ? "Measuring the options…" : "Building the engine…")); if (!PICK.building.test) top.appendChild(stop);
  fill.id = "peBuildFill"; txt.id = "peBuildText"; bar.appendChild(fill); bx.append(top, bar, txt);
  setTimeout(pickEngineProgressUi, 0);
  return bx;
}
async function mlTest(f, res) {                      // the model on the frame shown: before and after, whole and at full size
  const T = ML.test[res.path] = { busy: true };
  PICK.building = { path: res.path, frac: 0, phase: "Starting", t0: Date.now(), n: 1, test: true };
  PICK.building.timer = setInterval(pickEngineProgressUi, 1000);
  mlSide(); mlBadges(); mlSee(".pe-build");
  try {
    const r = await rpc("filter_preview", { state: backendState([S.current]), episode: S.current, frame: S.frame || 0, type: "ai", p: { call: "ai.model", args: { model: res.path, strength: "1" }, ...(PICK.eng[res.path] ? { engine: PICK.eng[res.path] } : {}) } });
    if (r.error) T.error = r.error; else T.r = r;
  } catch (x) { T.error = String(x); }
  T.busy = false; clearInterval(PICK.building.timer); PICK.building = null;
  mlAfterBuild(); setTimeout(() => mlSee(".ml-test"), 60);
}
function mlTestView(T) {
  if (T.error) return el("div", "vsf-warn", T.error);
  const box = el("div", "ml-test"), r = T.r, whole = T.whole, src = (b) => "data:image/jpeg;base64," + b;
  for (const [t, a] of [["Before", whole ? r.before : r.before_c], ["After", whole ? r.after : r.after_c]]) { const g = el("figure"), im = el("img"); im.src = src(a); g.append(im, el("figcaption", "dim", t)); box.appendChild(g); }
  const row = el("div", "ml-test-row"), sw = el("button", "link", whole ? "Show the detail" : "Show the whole picture"); sw.onclick = () => { T.whole = !whole; mlSide(); };
  row.append(el("span", "dim", `Frame ${r.frame} · ${r.size[0]}×${r.size[1]}${r.used ? " · " + r.used.on : ""}`), sw);
  const out = el("div"); out.append(box, row); return out;
}
async function mlDelete(res) {
  if (!confirm(`Delete ${res.file} from the disk?\n\n${res.path}\n\nThe file and the TensorRT engines built from it are removed. This cannot be undone.`)) return;
  const d = await rpc("ai_model_delete", { path: res.path });
  if (d && d.error) { status(d.error, "err"); return; }
  S.ai_files = (S.ai_files || []).filter((q) => q !== res.path); S.ai_hidden = (S.ai_hidden || []).filter((q) => q !== res.path);
  delete ML.status[res.path]; delete PICK.eng[res.path]; mlKeep(); ML.statusKey = ""; PICK.sel = null; vsfAiReload(); status(`${d.deleted} deleted.`, "ok"); log(`Model deleted: ${d.deleted}`, "ok");
}
function aiHideMany(items) {
  const paths = items.flatMap((f) => (f.variants || [f]).map((v) => v.path));
  S.ai_files = (S.ai_files || []).filter((q) => !paths.includes(q));
  S.ai_hidden = [...new Set([...(S.ai_hidden || []), ...paths])];
  ML.checked.clear(); PICK.sel = null; vsfAiReload();
  status(`${items.length} model${items.length === 1 ? "" : "s"} removed from the library (the files are still on disk). "Show hidden" brings them back.`, "ok");
}
