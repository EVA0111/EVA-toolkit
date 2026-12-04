// EVA toolkit - the model library (the Models tab of the Add window): a left column (library, groups, scale), rows with the model,
// whether its engine is ready and a + Add button; the details (Overview, Files, Engines, Groups) open inside the row.
// It runs inside the window of picker.js (PICK.only === "ai": pickRender / pickSide hand over to mlRender / mlSide) and reuses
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
  if (!s) { b.textContent = ""; b.classList.add("none"); return b; }
  if (s.n && s.fits) { b.textContent = "✓ ready"; b.classList.add("ok"); b.title = `An engine is built for this video: no waiting (${(s.precision || "").toUpperCase()}${s.shape ? " · " + s.shape[3] + "×" + s.shape[2] : s.dynamic ? " · any size" : ""})`; }
  else if (s.n) { b.textContent = "other size"; b.classList.add("part"); b.title = `${s.n} engine${s.n > 1 ? "s" : ""} built for other picture sizes: this video builds its own the first time`; }
  else { b.textContent = ""; b.classList.add("none"); }              // not built: nothing shown (it is built the first time the model runs; ▸ Engines builds it now)
  return b;
}
function mlBadgeGo(b) {                              // the label is a button: opens the row's Engines tab (choose / build)
  b.classList.add("clk");
  b.onclick = (e) => {
    e.stopPropagation(); ML.tab = "engines";
    const item = b.closest(".pk-item"); if (!item) return;
    if (item.classList.contains("open")) mlSide(); else item.querySelector(".pk-row").click();
  };
  return b;
}
function mlBadges() {                                // only the badges (the rows stay as they are, so nothing jumps)
  for (const row of $$("#vsfDlgRows .pk-row")) {
    const f = PICK.items.find((x) => x.pickId === row.dataset.id), old = row.querySelector(".ml-eng");
    if (f && old) old.replaceWith(mlBadgeGo(mlBadgeEl(f)));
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
}

// ---- the list
function mlToolbar(list) {
  const bar = el("div", "ml-bar");
  const sort = el("select"); sort.title = "Sort the list";
  for (const [k, t] of [["name", "Sort: name"], ["scale", "Sort: scale"], ["recent", "Sort: recently used"], ["engine", "Sort: engine ready first"]]) sort.append(new Option(t, k));
  sort.value = ML.sort; sort.onchange = () => { ML.sort = sort.value; pickRender(); };
  const rd = el("button", "ml-chip" + (ML.ready ? " on" : ""), "Engine ready"); rd.title = "Only the models that have an engine for this video";
  rd.onclick = () => { ML.ready = !ML.ready; pickRender(); };
  bar.append(sort, rd, el("span", "push"), el("span", "dim ml-count", `${list.length} model${list.length === 1 ? "" : "s"}`));
  return bar;
}
function mlRow(f, fav) {
  const open = PICK.sel && PICK.sel.pickId === f.pickId;
  const wrap = el("div", "pk-item" + (open ? " open" : ""));
  const r = el("div", "pk-row ml"); r._f = f; r.dataset.id = f.pickId; r.draggable = true;
  const star = el("button", "pk-star" + (fav.includes(f.pickId) ? " on" : ""), fav.includes(f.pickId) ? "★" : "☆"); star.title = "Favorite";
  star.onclick = (e) => { e.stopPropagation(); const v = pickStore("pickFav", []); pickSave("pickFav", v.includes(f.pickId) ? v.filter((x) => x !== f.pickId) : [...v, f.pickId]); pickRender(); };
  const t = el("div", "pk-t"), nf = (f.variants || []).length, gs = aiGroupsOf(f).map((g) => g.name);
  t.append(el("b", null, f.name), el("span", "pk-d", [f.scale ? `×${f.scale}` : "", ...gs, `${nf} file${nf === 1 ? "" : "s"}`].filter(Boolean).join(" · ")));
  const x = el("button", "ml-x", "✕"); x.title = "Remove from the library (the file stays on the disk)"; x.onclick = (e) => { e.stopPropagation(); aiHide(f); };
  const more = el("button", "pk-more", open ? "▾" : "▸"); more.title = "Files, engines and groups";
  const add = el("button", "pk-add", VSFB.replace ? "Use this" : "+ Add"); add.title = "Adds the model. Without a built engine, TensorRT builds one the first time it runs (once, a few minutes); ▸ Engines builds it now."; add.onclick = (e) => { e.stopPropagation(); pickAddRow(f, add); };
  r.append(star, t, mlBadgeGo(mlBadgeEl(f)), x, more, add);
  r.onclick = () => pickToggle(f, wrap, more);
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
  mlLoadStatus(mlItems());
  const wrap = el("div", "ml-wrap");
  wrap.appendChild(mlToolbar(shown));
  for (const f of shown) wrap.appendChild(mlRow(f, fav));
  if (!shown.length) {
    const none = !mlItems().length;
    wrap.appendChild(el("div", "pick-empty", none ? "No models yet. Use Manage models (top right) to add the folder that holds your .onnx models, or single files." : "No model matches. Change the search, the view or the filters."));
  }
  list.appendChild(wrap);
  pickFoot(shown.length);
  if (PICK.sel && !mlItems().some((f) => f.pickId === PICK.sel.pickId)) PICK.sel = null;
  else if (PICK.sel) PICK.sel = mlItems().find((f) => f.pickId === PICK.sel.pickId);       // the entry may have been rebuilt (files added / removed)
  if (PICK.sel && !PICK.host) PICK.sel = null;
  mlSide();
  list.scrollTop = keep;
}

// ---- the details inside an open row
function mlTabs(f) {
  const tabs = el("div", "ml-tabs");
  for (const [k, t] of [["overview", "Overview"], ["files", "Files"], ["engines", "Engines"], ["groups", "Groups"]]) {
    const b = el("button", ML.tab === k ? "on" : "", t); b.onclick = () => { ML.tab = k; mlSide(); }; tabs.appendChild(b);
  }
  return tabs;
}
function mlFact(k, v) { const d = el("div", "ml-fact"); d.append(el("span", "dim", k), el("span", null, v)); return d; }
function mlSide() {
  const side = PICK.host; if (!side) return;
  side.textContent = ""; side.className = "pk-x ml-side";
  const f = PICK.sel; if (!f) return;
  const res = aiResolve(f);
  side.appendChild(mlTabs(f));
  const body = el("div", "ml-body"); side.appendChild(body);
  if (ML.tab === "overview") {
    const s = ML.status[res.path];
    const eng = S.backend && S.backend !== "tensorrt" ? "Runs on PyTorch (no engines)"
      : !s ? "Checking…" : s.n && s.fits ? `Built for this video: ${(s.precision || "").toUpperCase()}${s.shape ? " · " + s.shape[3] + "×" + s.shape[2] : ""}` : s.n ? `${s.n} built for other picture sizes` : "Not built yet: built the first time it is used";
    body.append(mlFact("Kind", `${f.scale ? f.scale + "x " + (f.scale === 1 ? "restore" : "upscaler") : "AI model"} · ${res.mb} MB`),
                mlFact("Source", aiVariantLabel((f.variants || []).find((v) => v.path === res.path) || f.variants[0])),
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
    body.appendChild(el("div", "dim small", "Groups keep a long library in order. Drag a row onto a group in the left column to put it in."));
  }
}
function aiHideMany(items) {
  const paths = items.flatMap((f) => (f.variants || [f]).map((v) => v.path));
  S.ai_files = (S.ai_files || []).filter((q) => !paths.includes(q));
  S.ai_hidden = [...new Set([...(S.ai_hidden || []), ...paths])];
  ML.checked.clear(); PICK.sel = null; vsfAiReload();
  status(`${items.length} model${items.length === 1 ? "" : "s"} removed from the library (the files are still on disk). "Show hidden" brings them back.`, "ok");
}
