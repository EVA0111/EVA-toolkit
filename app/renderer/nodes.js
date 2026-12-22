// The nodes of the Filtering list: every filter, AI model and piece of code you add is a node of its own (one per S.vs_groups entry).
// A row: icon (what it is), full name, one plain line, on / off, one menu. A click anywhere on the row opens its settings; dragging the row
// moves it (up / down the list: it runs there; onto the Timeline: it runs only there).
// Older projects had groups of several: vsfMigrate splits them; "from" keeps them running as before (vsgraph.vsf_groups_ranged).
const vsfDescOpen = {};
const NODE_KIND = {
  ai: ["AI model", "#e8764c", '<path d="M8 1.8l1.5 4.2 4.2 1.5-4.2 1.5L8 13.2 6.5 9 2.3 7.5 6.5 6z"/><path d="M13 11.2v3M11.5 12.7h3"/>'],
  code: ["Your code", "#9a93ee", '<path d="M5.5 4.5L2 8l3.5 3.5M10.5 4.5L14 8l-3.5 3.5"/>'],
  jet: ["vs-jetpack filter", "#35b88c", '<path d="M2 4.5h12M2 8h12M2 11.5h12"/><circle cx="6" cy="4.5" r="1.6"/><circle cx="10.5" cy="8" r="1.6"/><circle cx="5" cy="11.5" r="1.6"/>'],
  vs: ["Plugin filter", "#58a0ea", '<path d="M2 4.5h12M2 8h12M2 11.5h12"/><circle cx="6" cy="4.5" r="1.6"/><circle cx="10.5" cy="8" r="1.6"/><circle cx="5" cy="11.5" r="1.6"/>'],
  app: ["App step", "#a3a9b8", '<rect x="2.5" y="2.5" width="11" height="11" rx="2"/><path d="M5.5 8l2 2 3.5-4"/>'],
};
const nodeKind = (f) => (f.type === "ai" ? "ai" : f.type === "code" ? "code" : f.type === "jet" || String(f.type).startsWith("jet_") ? "jet" : f.type === "vs" ? "vs" : "app");
const nodeName = (f) => f.label || (f.p && f.p.call) || f.type;
const nodeModel = (f) => (f.type === "ai" && f.p && f.p.args && f.p.args.model) || "";
function vsfOpenOnly(id) { for (const k of Object.keys(vsfOpen)) vsfOpen[k] = -1; vsfOpen[id] = 0; }        // the one just added is open, the others are one line

function nodeSub(g, f) {                             // the line under the name: [text, problem?]
  const add = [];
  if (g.only) { const n = (g.ranges || []).length; add.push(n ? `${n} range${n > 1 ? "s" : ""} only` : "no range yet, so off"); }
  if (f.type === "ai") {
    const c = aiSpec(nodeModel(f));
    if (c.error) return ["AI model · the file can't be read", c.error];
    if (c.problem) return ["AI model · can't be used here", `${c.problem} ${c.hint || ""}`];
    const st = parseFloat((f.p.args || {}).strength ?? "1");
    if (st < 1) add.unshift(`${Math.round(st * 100)} %`);
    return [["AI model", c.scale > 1 ? `Upscale ${c.scale}×` : c.scale === 1 ? "Restore" : "", ...add].filter(Boolean).join(" · ")];
  }
  const line = () => { const ls = String((f.p.args && f.p.args.code) || f.p.code || "").split("\n").map((x) => x.trim()).filter((x) => x && !x.startsWith("#")); return (ls[ls.length - 1] || "").slice(0, 90); };
  const what = f.type === "code" ? (f.doc ? f.doc.split("\n")[0] : line()) : f.eva ? (f.doc || "").replace(/^[^:]*:\s*/, "").split(/\.\s|\.$/)[0] : f.p.call;
  return [[NODE_KIND[nodeKind(f)][0], ...add, what].filter(Boolean).join(" · ")];
}

// ---- what a model runs on (asked again when the node is drawn and after each preview: the first preview may have built the engine)
const NODE_RUN = {};
function nodeRunText(f) {                            // [text, class, tooltip]
  const path = nodeModel(f), c = aiSpec(path), s = NODE_RUN[path], u = mlUsed(s), e = f.p.engine;
  const own = e && (e.precision || e.args || e.mix) ? ` · ${(s && ML.names[s.chosen]) || "your engine settings"}` : "";
  if (!c.kind || c.problem) return ["…", "", ""];
  if (u && u.on) {
    if (u.why && !/^TensorRT/.test(u.on)) return [`${u.on} (TensorRT can't build it)`, "warn", u.why];
    return [u.on + (mlOff(u) && !own ? `, ${(ML.names[u.option] || "full precision")}` : "") + (u.tiles ? ", in tiles" : "") + own, "ok", mlOff(u) && !own ? `FP16 would change this model's picture by ${mlOff(u)} levels` : ""];
  }
  if (!mlTrt(c)) return [S.backend === "directml" && /onnx$/i.test(path) ? "DirectML" : "PyTorch", "ok", ""];
  return ["TensorRT" + own + (s && s.fits ? ", engine ready" : ", engine built on first use"), s && s.fits ? "ok" : "", s && s.fits ? "" : "Once per model and picture size, up to a few minutes"];
}
async function nodeRunLoad() {                       // every open model node
  const open = (S.vs_groups || []).filter((g) => vsfOpen[g.id] === 0 && g.filters[0] && nodeModel(g.filters[0])).map((g) => g.filters[0]);
  if (!open.length) return;
  const engines = {}; for (const f of open) if (f.p.engine) engines[nodeModel(f)] = f.p.engine;
  try { Object.assign(NODE_RUN, (await rpc("ai_engine_status", { paths: [...new Set(open.map(nodeModel))], w: S.info ? S.info.width : 720, h: S.info ? S.info.height : 480, engines })).status || {}); } catch { return; }
  for (const e of $$(".nd-run")) { const g = S.vs_groups.find((x) => x.id === e.dataset.gid); if (g && g.filters[0] && nodeModel(g.filters[0])) nodeRunSet(e, g.filters[0]); }
}
function nodeRunSet(e, f) { const [t, c, tip] = nodeRunText(f); e.textContent = t; e.className = "nd-run " + c; e.title = tip; }

function nodeMenu(g, f, more, name) {
  const code = f.type === "code", ai = f.type === "ai";
  const rename = () => {
    const inp = el("input", "vk-rename"); inp.value = nodeName(f); name.replaceWith(inp); inp.focus(); inp.select();
    inp.onclick = (ev) => ev.stopPropagation();
    inp.onblur = () => { f.label = inp.value.trim() || f.label; vsgChanged(); };
    inp.onkeydown = (ev) => { ev.stopPropagation(); if (ev.key === "Enter") inp.blur(); if (ev.key === "Escape") { inp.value = f.label || ""; inp.blur(); } };
  };
  const items = [[ai ? "Change model…" : "Change filter…", () => vsfReplace(g, 0)]];
  if (ai) items.push(["Engine settings…", () => vsfEngineOpen(g, 0, false)]);
  items.push(["Duplicate", () => {
    const c = structuredClone(g); c.id = vsfNewGroup().id; delete c.filters[0].node;
    S.vs_groups.splice(S.vs_groups.findIndex((x) => x.id === g.id) + 1, 0, c); vsfOpenOnly(c.id); vsgChanged();
  }], ["Rename", rename]);
  if (code) {
    items.push([f.doc ? "Edit description…" : "Add a description…", () => { vsfDescOpen[g.id] = true; vsfOpen[g.id] = 0; renderVsGroups(); }]);
    items.push([f.node ? `Save changes to "${f.node}"` : "Save as my filter", () => vsfNodeSave(g, f)], ["Export as a file…", () => vsfNodeExport(f)]);
    if (f.node) items.push([`Delete "${f.node}" from my filters`, () => vsfNodeDelete(g, f), true]);
  }
  items.push(["Remove", () => { S.vs_groups = S.vs_groups.filter((x) => x.id !== g.id); vsgChanged(); status(`${nodeName(f)} removed. Undo brings it back.`); }, true]);
  vkMenu(more, items);
}

// ---- the settings
const nodeSlider = (min, max, step, value, unit, done) => {
  const s = el("input"), v = el("span", "ai-val", value + unit), w = el("div", "ai-sl");
  s.type = "range"; s.min = String(min); s.max = String(max); s.step = String(step); s.value = String(value);
  s.oninput = () => { v.textContent = s.value + unit; }; s.onchange = () => done(s.value);
  w.append(s, v); return w;
};
const nodeSwitch = (on, done) => { const l = el("label", "switch"), c = el("input"); c.type = "checkbox"; c.checked = on; c.onchange = () => done(c.checked); l.append(c, el("span")); return l; };
function nodeAiForm(g, f) {
  const form = el("div", "vsf-args ai-args"), A = f.p.args || (f.p.args = {}), c = aiSpec(A.model);
  const set = (k, v) => { f.p.args = { ...f.p.args, [k]: v }; vsgChanged(); };
  const row = (label, tip, node) => { const l = el("label", null, label); l.title = tip; form.append(l, node); };
  const st = parseFloat(A.strength ?? "1");
  row("Strength", "100 % = the model's full result, 0 % = a plain resize", nodeSlider(0, 100, 5, Math.round(100 * Math.max(0, Math.min(1, Number.isNaN(st) ? 1 : st))), " %", (v) => set("strength", String(+v / 100))));
  if (c.level) row(c.level.label, "How strong the noise is that the model should remove (its own setting)",
    nodeSlider(0, c.level.unit === 100 ? 100 : 75, 1, A.noise !== undefined && A.noise !== "" ? +A.noise : c.level.default, "", (v) => set("noise", v)));
  if (c.ref) {                                       // a model that takes a second picture
    const s = el("select"), list = [["@self", "The same picture"], ["@node", "Before the node above"], ["@place", "Before all nodes at this place"]];
    if (g.from) list.push(["@group", "Before its old group"], ["@prev", "Before the filter above, in its old group"]);
    for (const [v, t] of list) s.append(new Option(t, v));
    s.value = A.reference || (g.from ? "@group" : "@self"); if (s.selectedIndex < 0) s.value = "@self";
    s.onchange = () => set("reference", s.value);
    row("2nd picture", "The picture this model takes its colours or its guide from", s);
  }
  row("Keep my colours", "The model's detail with the colour and brightness of the picture before it (colour fix)", nodeSwitch(/^(on|1|true|yes)$/i.test(String(A.colour_fix ?? "off")), (on) => set("colour_fix", on ? "on" : "off")));
  const run = el("span", "nd-run"); run.dataset.gid = g.id; nodeRunSet(run, f);
  row("Runs on", "The program that runs this model. Engine settings are in the ⋯ menu", run);
  return form;
}
function nodeBody(g, f) {
  const body = el("div", "vk-body");
  if (vsfIvtcSpot(g)) {                              // next to Telecine: this node can do the IVTC itself (nodes of one old group together)
    const w = el("div", "nd-ivtc"), l = el("label", null, "IVTC"); l.title = "Replace the app's IVTC / PAL handling with this node";
    w.append(l, nodeSwitch(!!g.own_ivtc, (on) => { for (const x of S.vs_groups) if (x === g || (g.from && x.from === g.from && vsfIvtcSpot(x))) x.own_ivtc = on; vsgChanged(); }), el("span", "dim", "Do the IVTC myself (replaces the app's)"));
    body.appendChild(w);
    if (g.own_ivtc) body.appendChild(el("div", "note", "This gets the raw interlaced picture and must give progressive frames, e.g. vivtc.VFM (order 1) + vivtc.VDecimate, or tivtc.TFM + tivtc.TDecimate, or bwdif.Bwdif. The export uses its frame rate (constant frame rate)."));
  }
  if (f.type === "code") {
    if (vsfDescOpen[g.id]) {                         // the description is the line under the name; the field shows only while it is edited (⋯ menu)
      const d = el("input", "vk-desc edit one"); d.type = "text"; d.value = f.doc || ""; d.spellcheck = false;
      d.placeholder = "What it does (shown under the name and in the library when you save it)";
      d.onblur = () => { f.doc = d.value.trim(); delete vsfDescOpen[g.id]; vsgChanged(); };
      d.onkeydown = (ev) => { ev.stopPropagation(); if (ev.key === "Enter" || ev.key === "Escape") d.blur(); };
      body.appendChild(d); setTimeout(() => d.focus(), 0);
    }
    const ed = codeEditor((f.p.args && f.p.args.code) || f.p.code || "clip = clip", (v) => { f.p.args = { ...(f.p.args || {}), code: v }; vsgChanged(); }, true, "node:" + g.id + ":0", 190);
    const wrap = el("div", "vk-codewrap"), ap = el("button", "vk-apply chip", "Apply ⏎"), ta = ed.querySelector("textarea");      // appears only while there is something to apply
    ap.title = "Apply the code (Ctrl+Enter). The code gets `clip` in and sets `clip` out."; ap.onmousedown = (ev) => ev.preventDefault();
    ap.onclick = () => { ta.dispatchEvent(new Event("change")); ap.classList.remove("show"); };
    ta.addEventListener("input", () => ap.classList.add("show")); ta.addEventListener("change", () => ap.classList.remove("show"));
    wrap.append(ed, ap); body.appendChild(wrap);
  } else if (f.type === "ai") body.appendChild(nodeAiForm(g, f));
  else if (f.eva) body.appendChild(blockForm(f.type, f.p, () => vsgChanged()));
  else {
    if (f.doc) body.appendChild(el("div", "vk-desc", f.doc));
    const form = el("div", "vsf-args"), spec = f.argspec || [];
    if (!spec.length) form.appendChild(el("div", "vsf-doc", "No settings."));
    for (const a of spec) {
      const lab = el("label", null, a.name), inp = el("input"); lab.title = a.name; inp.type = "text"; inp.spellcheck = false;
      inp.value = f.p.args && f.p.args[a.name] !== undefined ? f.p.args[a.name] : ""; inp.placeholder = a.hint || "";
      inp.onchange = () => { f.p.args = { ...(f.p.args || {}), [a.name]: inp.value }; vsgChanged(); };
      form.append(lab, inp);
    }
    if (spec.length) form.appendChild(el("div", "vsf-doc", f.type === "vs" ? "Empty = the plugin's default. Lists: comma separated (e.g. 1,0,0)." : "Empty = the default. Values are Python (e.g. 2.0, True, [1, 2], 'text')."));
    body.appendChild(form);
  }
  return body;
}

// ---- the node
function vsfGroupEl(g) {
  const f = g.filters[0], open = vsfOpen[g.id] === 0, [word, colour, svg] = NODE_KIND[nodeKind(f)];
  if (g.on === false) { f.on = false; g.on = true; }                 // one switch per node
  const on = f.on !== false, box = el("div", "group vsf-group" + (open ? " nd-open" : "") + (on ? "" : " off"));
  box.dataset.gid = g.id; box.dataset.state = on && !(g.only && !(g.ranges || []).length) ? "on" : "off"; box.style.setProperty("--kc", colour);
  const head = el("div", "nd-head"), ic = el("span", "nd-ic"), tt = el("div", "nd-tt"), name = el("b", "nd-name", nodeName(f)), [sub, bad] = nodeSub(g, f), line = el("div", "nd-sub" + (bad ? " bad" : ""), sub);
  ic.innerHTML = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">${svg}</svg>`; ic.title = word;
  name.title = nodeModel(f) || f.from || f.p.call || ""; line.title = bad || (f.type !== "ai" && f.doc) || sub;
  tt.append(name, line);
  const sw = nodeSwitch(on, (v) => { f.on = v; vsgChanged(); }); sw.classList.add("vk-sw"); sw.title = "On / off";
  const more = el("button", "vk-ib vk-more", "⋯"); more.title = f.type === "ai" ? "Change model, engine settings, duplicate, rename, remove" : "Change, duplicate, rename, remove"; more.setAttribute("aria-label", "Menu of " + nodeName(f));
  more.onclick = (e) => { e.stopPropagation(); nodeMenu(g, f, more, name); };
  head.append(ic, tt, sw, more);
  head.title = `${vsfPoint(g) === "ivtc" ? "Runs instead of the app's IVTC" : "Runs " + vsfWhere(g)}. Click: settings. Drag: up or down to run it somewhere else, or onto the Timeline to run it only there`;
  head.tabIndex = 0; head.setAttribute("role", "button"); head.setAttribute("aria-expanded", String(open));
  const toggle = () => { vsfOpen[g.id] = open ? -1 : 0; renderVsGroups(); const h = document.querySelector(`.vsf-group[data-gid="${g.id}"] .nd-head`); if (h) h.focus({ preventScroll: true }); };
  head.onclick = (e) => { if (!e.target.closest("button, input, label")) toggle(); };
  head.onkeydown = (e) => { if (e.target === head && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); toggle(); } };
  head.draggable = true;
  head.ondragstart = (e) => { e.dataTransfer.setData("text/plain", g.id); e.dataTransfer.setData("application/x-eva-vsf", `${g.id}|0`); e.dataTransfer.effectAllowed = "copyMove"; box.classList.add("dragging"); };
  head.ondragend = () => { box.classList.remove("dragging"); vsfDropMark(null); };
  box.appendChild(head);
  if (open) { box.appendChild(nodeBody(g, f)); if (f.type === "ai") setTimeout(nodeRunLoad, 0); }
  return box;
}

// ---- dragging a node: between any two rows of the list (steps and nodes)
function nodeSlot(y) {                               // -> [the rows without the dragged one, the slot under the mouse]
  const rows = [...document.querySelectorAll('[data-panel="adjust"] > .group')].filter((x) => !x.classList.contains("dragging") && x.offsetParent);
  let k = 0; while (k < rows.length) { const r = rows[k].getBoundingClientRect(); if (y < r.top + r.height / 2) break; k++; }
  return [rows, k];
}
function nodeDrop(id, y) {
  const [rows, k] = nodeSlot(y), next = rows[k], step = rows.slice(0, k).reverse().find((x) => !x.classList.contains("vsf-group"));
  const at = S.vs_groups.findIndex((g) => g.id === id); if (at < 0) return;
  const [g] = S.vs_groups.splice(at, 1);
  g.after = step ? step.dataset.gid : ""; delete g.slot;
  if (!vsfIvtcSpot(g)) g.own_ivtc = false;
  const to = next && next.classList.contains("vsf-group") ? S.vs_groups.findIndex((x) => x.id === next.dataset.gid) : -1;
  if (to >= 0) S.vs_groups.splice(to, 0, g); else S.vs_groups.push(g);        // before the node under it, or the last one at that place
  vsgChanged();
}
