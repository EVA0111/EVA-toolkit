// Repair panel: the step list (names, on / off, what Analyze found), Analyze all, and which script lines belong to which step.
// (The old Chain mode, with its own list of blocks, is gone: filters are placed with "+ Add a filter" and the Timeline.)
"use strict";

const CHM = { lib: null, sel: null };
async function chainLibrary() {
  if (!CHM.lib) {                                    // one request however many callers ask at once
    CHM.pending = CHM.pending || rpc("block_library", {}).then((r) => { CHM.lib = r; return r; }).finally(() => { CHM.pending = null; });
    await CHM.pending;
  }
  return CHM.lib;
}
// ---------------------------------------------------------------- the Repair panel: Guided + the script
// The Guided panels as they were, with the script of their settings beside them when you want it ("</> Script").
// "Edit" in the script turns it into a text you type (Script mode); "Back to the panels" leaves it.
function rmodeUi() {                                  // the panels are always shown; the old side pane and Script mode are gone
  $("scriptPanel").classList.add("hidden");
  guidedBindSelect();
  setTimeout(layoutImage, 0);
}
function rmodeSync() { guidedBindSelect(); }
function guidedBindSelect() {                         // clicking a panel shows its lines in the script window
  for (const g of $$('.insp [data-panel="adjust"] > .group')) {
    if (g._selBound) continue;
    g._selBound = true;
    g.addEventListener("pointerdown", () => {
      CHM.sel = g;
      for (const x of $$('.insp [data-panel="adjust"] > .group')) x.classList.toggle("chain-sel", x === g);
      if (typeof scriptWinReveal === "function") scriptWinReveal(g);
    }, true);
  }
}
function initRepairModes() {
  S.rmode = "guided";
  $("btnScriptSide").onclick = () => scriptWinShow(!scriptWinOpen());
  $("btnAnalyzeAll").onclick = analyzeAll;
  $("btnRepairNext").onclick = () => goto("colour");
  rmodeUi();
}

// ---------------------------------------------------------------- one list: plain names, on / off, what was found
// main = the settings shown when a step is open (the rest is behind More); off / on = what the switch sets
const STEPS = {
  telecine: { name: "Telecine & interlacing", main: ["scan", "mode", "order"] },
  composite: { name: "Dots & rainbows", main: ["ai_model", "crawl", "rainbow"],
    // the model alone does nothing: it takes its strength from Dot crawl / Rainbows. It is your choice for every source, so the switch leaves it
    isOn: () => [S.crawl, S.rainbow, S.composite].some((v) => v && v !== "off"),
    off: { crawl: "off", rainbow: "off", composite: "off" }, on: () => ({ ...(S.ai_model === "off" ? { ai_model: "precise" } : {}), crawl: "normal", rainbow: "normal" }) },
  compression: { name: "MPEG blocks", main: ["deblock"], isOn: () => S.deblock && S.deblock !== "off", off: { deblock: "off" }, on: { deblock: "normal" } },
  halos: { name: "Halos", main: ["ghost", "halo_method", "ghost_strength"], isOn: () => S.ghost && S.ghost !== "off", off: { ghost: "off" }, on: { ghost: "auto" } },
  colour: { name: "Colour fix", main: ["sx", "sy", "bleed"],
    isOn: () => !String(S.bleed || "off").startsWith("off") || +S.sx || +S.sy || !!S.neutral,
    off: { bleed: "off|normal", sx: 0, sy: 0, neutral: false }, on: { bleed: "ai|normal", neutral: true } },
  crop: { name: "Crop", main: ["crop.l", "crop.r", "crop.t", "crop.b"], isOn: () => Object.values(S.crop || {}).some((v) => +v),
    off: { crop: { l: 0, r: 0, t: 0, b: 0 } }, on: {} },
  stab: { name: "Stabilizer", main: ["stab", "stab_level"], isOn: () => S.stab && S.stab !== "off", off: { stab: "off" }, on: { stab: "ustab" } },
  size: { name: "Size", main: ["aspect", "size"] },
  sharpen: { name: "Sharpen & lines", main: ["sharp.luma", "sharp.lines"], isOn: () => S.sharp && (+S.sharp.luma || +S.sharp.chroma || +S.sharp.lines),
    off: { sharp: { luma: 0, chroma: 0, lines: 0 } }, on: { sharp: { luma: 0.5 } } },
};
const FOUND_GID = { frames: "telecine", composite: "composite", block: "compression", ghost: "halos", chroma: "colour", stab: "stab", crop: "crop" };
function repairFound(kind, text) {                     // a short "found: ..." line for the step an Auto / Analyze measured
  const gid = FOUND_GID[kind];
  if (!gid || !text) return;
  let t = String(text).replace(/^[^:]{0,40}:\s*/, "").replace(/\s*\(suggestion.*$/, "");
  t = t.split(/(?<=[.;])\s|\s-\s/)[0].replace(/[.;]$/, "");
  t = t.replace(/\s*\([^)]*(\)|$)/g, "").replace(/\s{2,}/g, " ").trim();     // the measurements in brackets: in the log, not here
  S.found = S.found || {};
  S.found[gid] = t.length > 70 ? t.slice(0, 68) + "…" : t;
  simpleDecorate();
}
function stepSwitch(gid, on) {
  const st = STEPS[gid];
  S.stepSaved = S.stepSaved || {};
  if (!on) {                                           // remember what it was, so On brings exactly that back
    S.stepSaved[gid] = {};
    for (const k of Object.keys(st.off)) S.stepSaved[gid][k] = structuredClone(S[k]);
    for (const [k, v] of Object.entries(st.off)) changed(k, structuredClone(v));
  } else {
    const back = S.stepSaved[gid];
    const vals = back && Object.keys(back).length ? back : typeof st.on === "function" ? st.on() : st.on;
    for (const [k, v] of Object.entries(vals)) changed(k, k === "sharp" ? { ...(S.sharp || {}), ...v } : structuredClone(v));
    delete S.stepSaved[gid];
  }
  simpleDecorate();
}
function simpleDecorate() {
  const panel = document.querySelector('.insp [data-panel="adjust"]');
  if (!panel) return;
  for (const g of panel.querySelectorAll(":scope > .group[data-gid]")) {
    const gid = g.dataset.gid, st = STEPS[gid], head = g.querySelector(".group-head");
    if (!head) continue;
    if (st) {
      // the main settings stay, the rest is "more"
      for (const f of g.querySelectorAll(".field")) {
        if (f.closest(".rng-box")) continue;
        const b = f.querySelector("[data-bind]"), key = b ? b.dataset.bind : null;
        f.classList.toggle("adv-field", !key || !st.main.includes(key));
      }
      if (!g.querySelector(":scope > .more-btn")) {
        const mb = el("button", "link more-btn", "More ▾");
        mb.onclick = (e) => { e.stopPropagation(); g.classList.toggle("more-open"); mb.textContent = g.classList.contains("more-open") ? "Less ▴" : "More ▾"; };
        g.appendChild(mb);
      }
      // on / off
      let sw = head.querySelector(":scope .step-sw");
      if (st.isOn) {
        if (!sw) {
          sw = el("button", "step-sw"); sw.setAttribute("aria-label", "On / off");
          sw.addEventListener("click", (e) => { e.stopPropagation(); stepSwitch(gid, !st.isOn()); });
          const at = head.querySelector(".gcaret") || null;
          head.appendChild(sw);
          if (at) head.appendChild(at);
        }
        const on = !!st.isOn();
        sw.classList.toggle("on", on); sw.title = on ? "On - click to switch this step off" : "Off - click to switch it on";
        g.classList.toggle("step-off", !on);
      }
    }
    // what Analyze found
    let fd = head.querySelector(".found");
    const txt = S.found && S.found[gid];
    if (txt) {
      if (!fd) { fd = el("div", "found"); const sum = head.querySelector(".gsum"); (sum ? sum.parentNode : head).appendChild(fd); }
      fd.textContent = "found: " + txt;
    } else if (fd) fd.remove();
  }
}
// ---------------------------------------------------------------- one Analyze for everything
const ANALYZE_ALL = [["Telecine", null], ["Dots & rainbows", "composite"], ["MPEG blocks", "block"], ["Halos", "ghost"],
                     ["Colour fix", "chroma"], ["Crop", "crop"], ["Stabilizer", "stab"]];
async function analyzeAll() {
  if (!S.info || S.busy || S.analyzing) return;
  S.analyzing = true;
  const btn = $("btnAnalyzeAll"), bar = $("analyzeBar");
  bar.classList.remove("hidden");
  const quiet = { classList: { add() {}, remove() {} }, textContent: "" };
  try {
    for (let i = 0; i < ANALYZE_ALL.length; i++) {
      const [name, kind] = ANALYZE_ALL[i];
      btn.textContent = `Analyzing ${i + 1} / ${ANALYZE_ALL.length} · ${name}…`;
      bar.firstElementChild.style.width = (100 * i / ANALYZE_ALL.length) + "%";
      if (!kind) await telAnalyze(true);
      else if (kind === "crop") await autoCrop();
      else await autoGroup(kind, quiet);
      if (kind === "composite" && (S.ai_model === "field" || S.ai_model === "uni")) { await autoGroup("block", quiet); await autoGroup("ghost", quiet); i += 2; }
    }
    bar.firstElementChild.style.width = "100%";
    status("Analyzed: every step is set from what was found - check the picture (Compare) and change what does not look right.", "ok");
  } catch { /* logged */ }
  S.analyzing = false;
  btn.textContent = "Analyzed ✓ · analyze again";
  setTimeout(() => bar.classList.add("hidden"), 800);
  simpleDecorate();
}

// which script lines belong to which step (the script window lights them up when you click a panel)
const CHAIN_LINES = {                                  // which script lines belong to which block
  source: /dr\.source\(/, telecine: /ivtc_|ntsc_bob|pal_process|deblend|anti_alias|vs_filters\(clip, job, "(ivtc|after_ivtc)"\)/,
  composite: /xtalk|composite|cleanup|stablenet|uninet|ai_clean|vs_filters\(clip, job, "after_composite"\)/, compression: /deblock/,
  halos: /halo|ghost/, colour: /colour_fix|chroma_fix|repair_colour|neutral/, crop: /dr\.crop\(/, stab: /stabil|still_lock/,
  size: /resize_output|upscale|dr\.size/, sharpen: /sharpen|line_dark/, output: /set_output|output_format/,
};
