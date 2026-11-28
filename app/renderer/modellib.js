// EVA toolkit - the model library (+ Add a model): a navigation column (library, groups, scale, folders), a table of your models with the
// engine status of each, and a details pane with tabs (Overview, Files, Engines, Groups) and an always-visible Add button.
// It runs inside the library window of picker.js (PICK.only === "ai": pickRender / pickSide hand over to mlRender / mlSide) and reuses
// the model pieces there: aiSourceSection, aiGroupSection, pickEngines (the engine pane), aiResolve / aiAuto (which file a model uses).
const ML = { view: "all", sort: "name", ready: false, scales: new Set(), checked: new Set(), tab: "overview", status: {}, statusKey: "", newGroup: false, hint: "" };
const mlRecent = () => pickStore("mlRecent", []);
function mlTouch(name) { pickSave("mlRecent", [name, ...mlRecent().filter((x) => x !== name)].slice(0, 20)); }
const mlItems = () => PICK.items.filter((f) => f.kind === "ai");
const mlSize = () => (S.info ? `${S.info.width}x${S.info.height}` : "720x480");

// ---- engine status of every model (one request; refreshed when the picture size or the model list changes)
function mlSummary(engines) {                        // the engine rows of one model -> what the table shows
  const ok = (engines || []).filter((e) => e.usable), fit = ok.filter((e) => e.fits), best = (fit.length ? fit : ok)[0];
  return { n: ok.length, fits: fit.length > 0, precision: best ? best.precision : null, shape: best && !best.dynamic ? best.shape : null, dynamic: !!(best && best.dynamic) };
}
async function mlLoadStatus(items) {
  const paths = items.map((f) => aiResolve(f).path), key = paths.join("|") + "@" + mlSize();
  if (!paths.length || key === ML.statusKey) return;
  ML.statusKey = key;
  const w = S.info ? S.info.width : 720, h = S.info ? S.info.height : 480;
  try { const r = await rpc("ai_engine_status", { paths, w, h }); Object.assign(ML.status, r.status || {}); } catch { return; }
  if (PICK.only === "ai") mlBadges();
}
function mlBadgeEl(f) {
  const s = ML.status[aiResolve(f).path], b = el("span", "ml-eng");
  if (S.backend && S.backend !== "tensorrt") { b.textContent = "PyTorch"; b.classList.add("none"); b.title = "Engines are used with the TensorRT backend (Settings)."; return b; }
  if (!s) { b.textContent = "…"; b.classList.add("none"); return b; }
  if (s.n && s.fits) { b.textContent = `${(s.precision || "").toUpperCase()}${s.shape ? " · " + s.shape[3] + "×" + s.shape[2] : s.dynamic ? " · any size" : ""}`; b.classList.add("ok"); b.title = "An engine is built for this video: no waiting"; }
  else if (s.n) { b.textContent = "other size"; b.classList.add("part"); b.title = `${s.n} engine${s.n > 1 ? "s" : ""} built for other picture sizes: this video builds its own the first time`; }
  else { b.textContent = "not built"; b.classList.add("none"); b.title = "Built the first time the model is used (once, up to a few minutes)"; }
  return b;
}
function mlBadges() {                                // only the badges (the rows stay as they are, so nothing jumps)
  for (const row of $$("#vsfDlgRows .ml-row")) {
    const f = PICK.items.find((x) => x.pickId === row.dataset.id), old = row.querySelector(".ml-eng");
    if (f && old) old.replaceWith(mlBadgeEl(f));
  }
}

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
    if (ML.ready) { const s = ML.status[aiResolve(f).path]; if (!(s && s.n && s.fits)) return false; }
    return true;
  });
  const ready = (f) => { const s = ML.status[aiResolve(f).path]; return s && s.n && s.fits ? 0 : s && s.n ? 1 : 2; };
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
  sec("Model folders");
  nav.appendChild(PICK.nodes.vsfAiBar);
}

// ---- the table
function mlToolbar(list) {
  const bar = el("div", "ml-bar");
  if (ML.checked.size) {
    const names = [...ML.checked], box = el("div", "ml-bulk");
    box.append(el("b", null, `${names.length} selected`));
    const sel = el("select"); sel.append(new Option("Add to group…", ""));
    for (const g of aiGroups()) sel.append(new Option(g.name, g.id));
    sel.append(new Option("+ New group…", "new"));
    sel.onchange = () => {
      if (sel.value === "new") { ML.newGroup = true; ML.pendingAdd = names; pickRender(); return; }
      const g = aiGroups().find((x) => x.id === sel.value); if (!g) return;
      for (const m of names) if (!g.models.includes(m)) g.models.push(m);
      saveSettings(); status(`${names.length} model${names.length === 1 ? "" : "s"} added to "${g.name}".`, "ok"); ML.checked.clear(); pickRender();
    };
    const rm = el("button", null, "Remove from library"); rm.title = "Hide them in the library (the files stay on the disk)";
    rm.onclick = () => { const its = mlItems().filter((f) => ML.checked.has(f.name)); aiHideMany(its); };
    const clr = el("button", "link", "Clear"); clr.onclick = () => { ML.checked.clear(); pickRender(); };
    box.append(sel, rm, clr); bar.appendChild(box); return bar;
  }
  const sort = el("select"); sort.title = "Sort the table";
  for (const [k, t] of [["name", "Sort: name"], ["scale", "Sort: scale"], ["recent", "Sort: recently used"], ["engine", "Sort: engine ready first"]]) sort.append(new Option(t, k));
  sort.value = ML.sort; sort.onchange = () => { ML.sort = sort.value; pickRender(); };
  const rd = el("button", "ml-chip" + (ML.ready ? " on" : ""), "Engine ready"); rd.title = "Only the models that have an engine for this video";
  rd.onclick = () => { ML.ready = !ML.ready; pickRender(); };
  bar.append(sort, rd, el("span", "push"), el("span", "dim ml-count", `${list.length} model${list.length === 1 ? "" : "s"}`));
  return bar;
}
function mlRow(f, fav) {
  const sel = PICK.sel && PICK.sel.pickId === f.pickId;
  const r = el("div", "ml-row" + (sel ? " sel" : "")); r.dataset.id = f.pickId; r.draggable = true;
  const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = ML.checked.has(f.name); cb.title = "Tick one model (hold Ctrl to tick several, to put them in a group together)";
  cb.onclick = (e) => {
    e.stopPropagation();
    if (cb.checked) { if (!e.ctrlKey) ML.checked.clear(); ML.checked.add(f.name); } else ML.checked.delete(f.name);   // one tick at a time; Ctrl keeps the others
    pickRender();
  };
  const star = el("button", "ml-star" + (fav.includes(f.pickId) ? " on" : ""), fav.includes(f.pickId) ? "★" : "☆"); star.title = "Favorite";
  star.onclick = (e) => { e.stopPropagation(); const v = pickStore("pickFav", []); pickSave("pickFav", v.includes(f.pickId) ? v.filter((x) => x !== f.pickId) : [...v, f.pickId]); pickRender(); };
  const nm = el("div", "ml-name"), gs = aiGroupsOf(f).map((g) => g.name);
  nm.append(el("b", null, f.name), el("span", "ml-sub", [...gs, `${(f.variants || []).length} file${(f.variants || []).length === 1 ? "" : "s"}`].join(" · ")));
  const x = el("button", "ml-x", "✕"); x.title = "Remove from the library (the file stays on the disk)"; x.onclick = (e) => { e.stopPropagation(); aiHide(f); };
  r.append(cb, star, nm, el("span", "ml-sc", f.scale ? `${f.scale}x` : "–"), el("span", "ml-fm", f.fmts || ""), mlBadgeEl(f), x);
  r.onclick = () => { PICK.sel = f; VSFB.sel = f; for (const c of $$("#vsfDlgRows .ml-row")) c.classList.toggle("sel", c === r); mlSide(); };
  r.ondblclick = () => pickAdd(f);
  r.ondragstart = (e) => { const names = ML.checked.has(f.name) ? [...ML.checked] : [f.name]; e.dataTransfer.setData("text/plain", "ml:" + names.join("|")); e.dataTransfer.effectAllowed = "copy"; };
  return r;
}
function mlRender() {
  PICK.nodes = PICK.nodes || {};
  for (const id of ["pickChips", "vsfAiBar"]) { const n = $(id); if (n) PICK.nodes[id] = n; }
  const nav = $("vsfDlgCats"), main = $("vsfDlg").querySelector(".pick-main");
  nav.textContent = "";
  main.insertBefore(PICK.nodes.pickChips, main.firstChild); PICK.nodes.pickChips.classList.add("hidden");
  const list = $("vsfDlgRows"); list.textContent = "";
  if (!VSF_LIB) { list.appendChild(el("div", "pick-empty", "Loading…")); pickFoot(0); return; }
  mlNav(nav); vsfAiBar();
  const shown = mlShown(), fav = pickStore("pickFav", []);
  mlLoadStatus(mlItems());
  const wrap = el("div", "ml-wrap");
  wrap.appendChild(mlToolbar(shown));
  const head = el("div", "ml-row ml-head");
  head.append(el("span"), el("span"), el("span", null, "Model"), el("span", "ml-sc", "Scale"), el("span", "ml-fm", "Files"), el("span", null, "Engine"), el("span"));
  wrap.appendChild(head);
  for (const f of shown) wrap.appendChild(mlRow(f, fav));
  if (!shown.length) {
    const none = !mlItems().length;
    const m = el("div", "pick-empty", none ? "No models yet. Add the folder that holds your .onnx models (or single files) in Model folders on the left." : "No model matches. Change the search, the view or the filters.");
    wrap.appendChild(m);
  }
  list.appendChild(wrap);
  pickFoot(shown.length);
  if (PICK.sel && !mlItems().some((f) => f.pickId === PICK.sel.pickId)) PICK.sel = null;
  else if (PICK.sel) PICK.sel = mlItems().find((f) => f.pickId === PICK.sel.pickId);       // the entry may have been rebuilt (files added / removed)
  mlSide();
}

// ---- the details pane
function mlTabs(f) {
  const tabs = el("div", "ml-tabs");
  for (const [k, t] of [["overview", "Overview"], ["files", "Files"], ["engines", "Engines"], ["groups", "Groups"]]) {
    const b = el("button", ML.tab === k ? "on" : "", t); b.onclick = () => { ML.tab = k; mlSide(); }; tabs.appendChild(b);
  }
  return tabs;
}
function mlFact(k, v) { const d = el("div", "ml-fact"); d.append(el("span", "dim", k), el("span", null, v)); return d; }
function mlSide() {
  const side = $("pickSide"); side.textContent = ""; side.className = "pick-side ml-side";
  const f = PICK.sel;
  if (!f) { side.appendChild(el("div", "pick-side-empty", "Pick a model to see its files, engines and groups. Double-click a row adds it straight away.")); return; }
  const res = aiResolve(f), fav = pickStore("pickFav", []), isFav = fav.includes(f.pickId);
  const head = el("div", "ml-head2");
  const ic = el("div", "pick-ico", "✦"); ic.style.background = "#b0546a";
  const t = el("div", "ml-title"); t.append(el("h3", null, f.name), el("div", "dim", `${f.scale ? f.scale + "x " + (f.scale === 1 ? "restore" : "upscaler") : "AI model"} · ${(f.variants || []).length} file${(f.variants || []).length === 1 ? "" : "s"} · ${res.mb} MB`));
  const star = el("button", "ml-star big" + (isFav ? " on" : ""), isFav ? "★" : "☆"); star.title = "Favorite";
  star.onclick = () => { const v = pickStore("pickFav", []); pickSave("pickFav", v.includes(f.pickId) ? v.filter((x) => x !== f.pickId) : [...v, f.pickId]); pickRender(); };
  head.append(ic, t, star); side.appendChild(head);
  side.appendChild(mlTabs(f));
  const body = el("div", "ml-body"); side.appendChild(body);
  if (ML.tab === "overview") {
    const s = ML.status[res.path];
    const eng = S.backend && S.backend !== "tensorrt" ? "Runs on PyTorch (no engines)"
      : !s ? "Checking…" : s.n && s.fits ? `Built for this video: ${(s.precision || "").toUpperCase()}${s.shape ? " · " + s.shape[3] + "×" + s.shape[2] : ""}` : s.n ? `${s.n} built for other picture sizes` : "Not built yet: built the first time it is used";
    body.append(mlFact("Source", (f.variants || []).length > 1 ? aiVariantLabel((f.variants || []).find((v) => v.path === res.path) || f.variants[0]) : aiVariantLabel(f.variants[0])),
                mlFact("Engine", eng), mlFact("File", res.file));
    const gs = aiGroupsOf(f); body.appendChild(mlFact("Groups", gs.length ? gs.map((g) => g.name).join(", ") : "none yet"));
    const row = el("div", "ml-links");
    const eb = el("button", "link", "Engines…"); eb.onclick = () => { ML.tab = "engines"; mlSide(); };
    const gb = el("button", "link", "Groups…"); gb.onclick = () => { ML.tab = "groups"; mlSide(); };
    row.append(eb, gb);
    if (window.api && window.api.showItem) { const ob = el("button", "link", "Show the file"); ob.onclick = () => window.api.showItem(res.path); row.appendChild(ob); }
    body.appendChild(row);
  } else if (ML.tab === "files") {
    if ((f.variants || []).length > 1) body.appendChild(aiSourceSection(f));
    else body.appendChild(mlFact("File", `${res.file} · ${res.mb} MB`));
    body.appendChild(el("div", "dim small", res.path));
    const acts = el("div", "pe-acts");
    const hide = el("button", null, "Remove from library"); hide.title = "Hide this model in the library: the files and their engines stay"; hide.onclick = () => aiHide(f);
    const kill = el("button", "pe-stop", "Delete this file…"); kill.title = "Delete the selected file and the engines built from it from the disk";
    kill.onclick = async () => {
      if (!confirm(`Delete ${res.file} from the disk?\n\n${res.path}\n\nThe file and the TensorRT engines built from it are removed. This cannot be undone.`)) return;
      const d = await rpc("ai_model_delete", { path: res.path });
      if (d && d.error) { status(d.error, "err"); return; }
      S.ai_files = (S.ai_files || []).filter((q) => q !== res.path); S.ai_hidden = (S.ai_hidden || []).filter((q) => q !== res.path);
      delete ML.status[res.path]; ML.statusKey = ""; PICK.sel = null; vsfAiReload(); status(`${d.deleted} deleted.`, "ok"); log(`Model deleted: ${d.deleted}`, "ok");
    };
    acts.append(hide, kill); body.appendChild(acts);
  } else if (ML.tab === "engines") {
    const host = el("div", "pick-eng"); body.appendChild(host); pickEngines(res, host);
  } else {
    body.appendChild(aiGroupSection(f));
    body.appendChild(el("div", "dim small", "Groups keep a long library in order. Drag rows onto a group in the left column, or select several rows and use Add to group."));
  }
  const acts = el("div", "ml-acts");
  const add = el("button", "primary", VSFB.replace ? "Use this instead" : VSFB.onAdd ? "Add to the chain" : "Add"); add.onclick = () => pickAdd(f);
  acts.appendChild(add); side.appendChild(acts);
}
function aiHideMany(items) {
  const paths = items.flatMap((f) => (f.variants || [f]).map((v) => v.path));
  S.ai_files = (S.ai_files || []).filter((q) => !paths.includes(q));
  S.ai_hidden = [...new Set([...(S.ai_hidden || []), ...paths])];
  ML.checked.clear(); PICK.sel = null; vsfAiReload();
  status(`${items.length} model${items.length === 1 ? "" : "s"} removed from the library (the files are still on disk). "Show hidden" brings them back.`, "ok");
}
