// EVA toolkit - dependencies: what the engine needs next to the app, where it comes from, and the installer.
// Everything goes into <root>\runtime\ (nothing outside the folder, no registry, no PATH): the copy keeps working
// when the folder is moved or put on another drive. Downloads come from the official places only:
//   Python 3.12 (python.org's NuGet package), PyTorch (download.pytorch.org), TensorRT / VapourSynth + plugins (PyPI),
//   ffmpeg (gyan.dev release build), MKVToolNix (mkvtoolnix.download).
const { net } = require("electron");
const { spawn, execFile } = require("child_process");
const crypto = require("crypto");
const path = require("path");
const fs = require("fs");

const TAR = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe");   // unpacks .zip and .7z

function layout(root) {
  const rt = path.join(root, "runtime");
  return {
    root, rt,
    python: path.join(rt, "python", "python.exe"),
    ffmpeg: path.join(rt, "ffmpeg", "ffmpeg.exe"),
    ffprobe: path.join(rt, "ffmpeg", "ffprobe.exe"),
    stampFf: path.join(rt, "ffmpeg", "dvdrestore-ffmpeg.txt"),
    mkvmerge: path.join(rt, "mkvtoolnix", "mkvmerge.exe"),
    avisynth: path.join(rt, "avisynth", "AviSynth.dll"),
    downloads: path.join(rt, "downloads"),
    req: path.join(root, "core", "requirements.txt"),
    gpuChoice: path.join(rt, "gpu.txt"),                      // cuda / rocm / directml: which packages runtime\python has (or gets)
    reqView: path.join(root, "core", "requirements-vsview.txt"),
    stamp: path.join(rt, "python", "dvdrestore-packages.txt"),
    stampView: path.join(rt, "python", "dvdrestore-vsview.txt"),
  };
}

const COMPONENTS = [
  { id: "python", name: "Python 3.12", what: "runs the engine", size: 15e6, required: true,
    url: "https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg", file: "python-3.12.10.nupkg" },
  { id: "packages", name: "PyTorch, TensorRT, VapourSynth + plugins", size: 5.3e9, required: true,
    what: "the neural networks (CUDA 13), the GPU engines and the video filters - most of the download" },
  // the "full" build: the "essentials" one has no DVD-Video reader (libdvdnav), so .iso / VIDEO_TS would show no titles
  { id: "ffmpeg", name: "ffmpeg", what: "reads discs (DVD-Video) and files, encodes the result", size: 76e6, required: true,
    url: "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-full_build.7z", file: "ffmpeg-9.1-full_build.7z",
    fallback: "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-full.7z" },
  { id: "mkvtoolnix", name: "MKVToolNix", what: "puts video, audio and subtitles together (.mkv)", size: 31e6, required: true,
    url: "https://mkvtoolnix.download/windows/releases/103.0/mkvtoolnix-64-bit-103.0.7z", file: "mkvtoolnix-103.0.7z" },
  { id: "vsview", name: "vsview (optional)", what: "frame-accurate preview window for the Script step", size: 700e6, required: false },
  // the portable "files only" build of AviSynth+ (GPL, downloaded from its own release page, nothing is installed system-wide). An installed
  // AviSynth+ (64-bit) counts too and is the one used.
  { id: "avisynth", name: "AviSynth+ 64-bit (optional)", what: "runs the AviSynth code step: your AviSynth plugins and scripts (not needed for anything else)",
    size: 19e6, required: false,
    url: "https://github.com/AviSynth/AviSynthPlus/releases/download/v3.7.6/AviSynthPlus_3.7.6_20261025-filesonly.7z",
    file: "AviSynthPlus_3.7.6_20261025-filesonly.7z" },
];

function hashFile(p) {
  try { return crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex").slice(0, 16); } catch { return ""; }
}
function readStamp(p) { try { return fs.readFileSync(p, "utf-8").trim(); } catch { return ""; } }

// ---------------------------------------------------------------- the graphics card: which PyTorch / runtime to install
// cuda: NVIDIA (PyTorch CUDA 13 + TensorRT, requirements.txt as it is). rocm: AMD Radeon RX 7000 / 9000 with AMD's PyTorch
// (requirements-rocm.txt). directml: any other AMD / Intel GPU (CPU PyTorch + ONNX Runtime DirectML, requirements-directml.txt).
// The last two are requirements.txt without its NVIDIA lines plus their own file, written to runtime\eva-requirements-<kind>.txt.
const GPU_KINDS = {
  cuda: "NVIDIA GeForce / RTX (CUDA + TensorRT)",
  rocm: "AMD Radeon RX 7000 / 9000 (AMD's PyTorch, ROCm)",
  directml: "Other AMD, Intel or older NVIDIA graphics (DirectML)",
};
const NVIDIA_ONLY = ["torch", "torchvision", "triton-windows", "tensorrt-cu13", "tensorrt-cu13-bindings", "tensorrt-cu13-libs",
                     "vapoursynth-mlrt-trt", "cuda-bindings", "cuda-pathfinder"];
// NVIDIA cards from before Turing (GeForce GTX 10 and older, TITAN X / Xp / V, Quadro K / M / P / GV ...): CUDA 13 dropped them, so neither this
// PyTorch nor TensorRT runs there - they use DirectML
const OLD_NVIDIA = /GTX\s*(TITAN|[4-9]\d\d|10\d\d)(?!\d)|\bGT\s*\d{3,4}|GeForce\s*\d{3}M|MX\s*[1-3]\d\d|TITAN\s*(X|V|Z|BLACK)|Quadro\s*(K|M|P|GV|GP)\s*\d|Tesla\s*[KMPV]\d|\bNVS\b/i;
const MIN_DRIVER = 580;                                        // what CUDA 13 needs
let _gpus = null;
function gpus() {                                              // [{name, vendor, old, driver}] of this PC's display adapters (once)
  if (_gpus) return _gpus;
  _gpus = [];
  try {
    const out = require("child_process").execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
      "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.PNPDeviceID + '|' + $_.DriverVersion }"], { encoding: "utf-8", windowsHide: true, timeout: 15000 });
    for (const l of out.split(/\r?\n/)) {
      const [name, pnp, drv] = l.split("|");
      if (!name || !pnp) continue;
      const v = (pnp.match(/VEN_([0-9A-F]{4})/i) || [])[1] || "";
      const g = { name: name.trim(), vendor: { "10DE": "nvidia", "1002": "amd", "8086": "intel" }[v.toUpperCase()] || "" };
      if (g.vendor === "nvidia") {
        g.old = OLD_NVIDIA.test(g.name);
        const d = (drv || "").replace(/\D/g, "").slice(-5);     // Windows says 32.0.15.8097 for driver 580.97
        if (d.length === 5) g.driver = +d / 100;
      }
      _gpus.push(g);
    }
  } catch { /* unknown: NVIDIA is assumed below */ }
  return _gpus;
}
function suggestedGpu() {
  const g = gpus();
  if (!g.length || g.some((x) => x.vendor === "nvidia" && !x.old)) return "cuda";
  // AMD's PyTorch runs on the Radeon RX 7000 / 9000 and Radeon AI PRO cards (RDNA 3 / 4), not on older ones or built-in graphics
  if (g.some((x) => x.vendor === "amd" && /RX\s*(7\d{3}|9\d{3})|AI PRO/i.test(x.name))) return "rocm";
  return "directml";
}
function gpuNote(kind) {                                       // what stands in the way of the chosen kind on this PC ("" = nothing)
  const nv = gpus().filter((x) => x.vendor === "nvidia");
  if (kind !== "cuda" || !nv.length) return "";
  const ok = nv.filter((x) => !x.old);
  if (!ok.length) return `${nv[0].name} is too old for this choice (NVIDIA's CUDA 13 needs a GTX 16 / RTX 20 or newer): nothing would run on it. Choose DirectML.`;
  const d = ok.find((x) => x.driver);
  if (d && d.driver < MIN_DRIVER) return `Your NVIDIA driver (${d.driver.toFixed(2)}) is too old: version ${MIN_DRIVER} or newer is needed. Update it first (nvidia.com/drivers), or the models run on the processor, very slowly.`;
  return "";
}
function gpuChoice(L) {
  const k = readStamp(L.gpuChoice);
  return GPU_KINDS[k] ? k : suggestedGpu();
}
function reqFor(L, kind) {                                     // the package list for this kind of GPU (written for rocm / directml)
  if (kind === "cuda") return L.req;
  const norm = (n) => n.toLowerCase().replace(/[_.]/g, "-");
  const base = fs.readFileSync(L.req, "utf-8").split(/\r?\n/).filter((l) => {
    const t = l.trim();
    if (t.startsWith("--")) return false;                      // NVIDIA's / PyTorch CUDA's indexes, binary rules: the variant brings its own
    const m = t.match(/^([A-Za-z0-9_.-]+)\s*(==|@|>=|<=|~=|$)/);
    return !(m && NVIDIA_ONLY.includes(norm(m[1])));
  });
  const own = fs.readFileSync(path.join(L.root, "core", `requirements-${kind}.txt`), "utf-8");
  const out = path.join(L.rt, `eva-requirements-${kind}.txt`);
  fs.mkdirSync(L.rt, { recursive: true });
  const text = `# made by the Dependencies window from core\\requirements.txt (without the NVIDIA lines) + core\\requirements-${kind}.txt\n${own}\n${base.join("\n")}\n`;
  if (readStamp(out) !== text.trim()) fs.writeFileSync(out, text);
  return out;
}

// state of every component: "ok", "missing" or "update" (the package list changed since it was installed)
function check(root, pick = null) {
  const L = layout(root);
  const gpu = pick && GPU_KINDS[pick] ? pick : gpuChoice(L);    // pick: the card picked in the window (not saved until it installs)
  let req = L.req;
  try { req = reqFor(L, gpu); } catch { /* the variant file is missing: the NVIDIA list */ }
  const st = {};
  st.python = fs.existsSync(L.python) ? "ok" : "missing";
  const want = hashFile(req), have = readStamp(L.stamp);
  st.packages = st.python !== "ok" || !have ? "missing" : (have === want ? "ok" : "update");
  // the stamp names the build that was installed: an older choice (the essentials build) shows "update needed"
  const ff = COMPONENTS.find((c) => c.id === "ffmpeg");
  st.ffmpeg = !(fs.existsSync(L.ffmpeg) && fs.existsSync(L.ffprobe)) ? "missing" : (readStamp(L.stampFf) === ff.file ? "ok" : "update");
  st.mkvtoolnix = fs.existsSync(L.mkvmerge) ? "ok" : "missing";
  const wantV = hashFile(L.reqView), haveV = readStamp(L.stampView);
  st.vsview = !haveV || st.python !== "ok" ? "missing" : (haveV === wantV ? "ok" : "update");
  st.avisynth = fs.existsSync(path.join(process.env.SystemRoot || "C:\\Windows", "System32", "AviSynth.dll")) || fs.existsSync(L.avisynth) ? "ok" : "missing";
  const PKG = {                                                // the package row as it is for the chosen card
    rocm: { name: "PyTorch (AMD ROCm), VapourSynth + plugins", what: "the neural networks on the AMD GPU (AMD's PyTorch, ROCm 7.2.1) and the video filters - most of the download", size: 2.8e9 },
    directml: { name: "PyTorch, ONNX Runtime DirectML, VapourSynth + plugins", what: "the neural networks on the GPU through DirectML (AMD / Intel) and the video filters", size: 0.9e9 },
  }[gpu] || {};
  const list = COMPONENTS.map((c) => ({ id: c.id, name: c.name, what: c.what, size: c.size, required: c.required, state: st[c.id], ...(c.id === "packages" ? PKG : {}) }));
  const ready = list.every((c) => !c.required || c.state === "ok");
  return { ready, list, folder: L.rt, gpu, gpuSuggested: suggestedGpu(), gpuKinds: GPU_KINDS, gpus: gpus(), gpuNote: gpuNote(gpu) };
}

// ---------------------------------------------------------------- helpers

function download(url, dest, onProgress, signal) {
  return new Promise((resolve, reject) => {
    const part = dest + ".part";
    const out = fs.createWriteStream(part);
    const req = net.request({ url, redirect: "follow" });
    req.setHeader("User-Agent", "EVAtoolkit/" + require("./package.json").version.split("-")[0]);
    let got = 0, total = 0, last = 0;
    const abort = () => { try { req.abort(); } catch {} out.destroy(); reject(new Error("cancelled")); };
    if (signal) signal.onCancel = abort;
    req.on("response", (res) => {
      if (res.statusCode >= 400) { out.destroy(); return reject(new Error(`download failed: HTTP ${res.statusCode} (${url})`)); }
      total = Number(res.headers["content-length"] || 0);
      res.on("data", (b) => {
        out.write(b); got += b.length;
        const now = Date.now();
        if (now - last > 200) { last = now; onProgress(got, total); }
      });
      res.on("end", () => out.end(() => {
        onProgress(got, total || got);
        if (total && got < total) return reject(new Error("download was cut off - try again"));
        try { fs.renameSync(part, dest); } catch (e) { return reject(e); }
        resolve(dest);
      }));
      res.on("error", (e) => { out.destroy(); reject(e); });
    });
    req.on("error", (e) => { out.destroy(); reject(e); });
    req.end();
  });
}

function run(cmd, args, opts, onLine, signal) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { windowsHide: true, ...opts });
    if (signal) signal.onCancel = () => { try { execFile("taskkill", ["/pid", String(p.pid), "/t", "/f"]); } catch {} };
    let tail = [];
    const feed = (buf) => String(buf).split(/\r?\n|\r/).forEach((l) => {
      if (!l.trim()) return;
      tail.push(l); if (tail.length > 30) tail.shift();
      onLine && onLine(l);
    });
    p.stdout && p.stdout.on("data", feed);
    p.stderr && p.stderr.on("data", feed);
    p.on("error", reject);
    p.on("exit", (code) => code === 0 ? resolve() : reject(new Error(signal && signal.cancelled ? "cancelled" :
      `${path.basename(cmd)} stopped (code ${code}):\n` + tail.slice(-8).join("\n"))));
  });
}

function rmrf(p) { try { fs.rmSync(p, { recursive: true, force: true }); } catch {} }

function freeBytes(dir) {
  try { const s = fs.statfsSync(dir); return s.bavail * s.bsize; } catch { return Infinity; }
}

// ---------------------------------------------------------------- installers

// Unpacks an archive into dest. Windows' own tar.exe opens .zip but on some Windows 10 builds cannot read .7z ("LZMA codec is unsupported"):
// then an installed 7-Zip is used, or the official standalone 7zr.exe (7-Zip 26.06, public domain; downloaded once, SHA-256 checked).
const SEVENZR = { url: "https://github.com/ip7z/7zip/releases/download/26.06/7zr.exe", file: "7zr-26.06.exe",
                  sha256: "e80db2dad715a6c5adabe292d31ed54e11f4e9b99ca349827b50573b175891bc" };

function sha256(p) { try { return crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex"); } catch { return ""; } }

async function sevenZip(L, id, ui, signal) {
  for (const base of [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.ProgramW6432]) {
    const x = base && path.join(base, "7-Zip", "7z.exe");
    if (x && fs.existsSync(x)) return x;                       // the user's own 7-Zip
  }
  const dst = path.join(L.rt, "tools", SEVENZR.file);
  if (sha256(dst) === SEVENZR.sha256) return dst;
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  ui.status(id, "downloading");
  ui.log(id, "tar.exe cannot open .7z files on this Windows - downloading 7-Zip's extractor (0.6 MB)");
  await download(SEVENZR.url, dst, (g, t) => ui.progress(id, g, t), signal);
  if (sha256(dst) !== SEVENZR.sha256) { fs.rmSync(dst, { force: true }); throw new Error("the downloaded 7-Zip extractor did not match its checksum - try again"); }
  return dst;
}

async function unpack(L, arc, dest, id, ui, signal) {
  fs.mkdirSync(dest, { recursive: true });
  if (!process.env.EVA_FORCE_7Z) {                            // EVA_FORCE_7Z=1: test the 7-Zip route on a PC where tar works
    try { await run(TAR, ["-xf", arc, "-C", dest], {}, null, signal); return; }
    catch (e) {
      if ((signal && signal.cancelled) || !/\.7z$/i.test(arc)) throw e;
      rmrf(dest); fs.mkdirSync(dest, { recursive: true });      // whatever tar half-wrote
    }
  }
  const x = await sevenZip(L, id, ui, signal);
  ui.status(id, "unpacking");
  await run(x, ["x", "-y", "-bso0", "-bsp0", "-o" + dest, arc], {}, null, signal);
}

async function get(L, c, ui, signal) {
  fs.mkdirSync(L.downloads, { recursive: true });
  const dest = path.join(L.downloads, c.file);
  if (fs.existsSync(dest)) return dest;                       // left from an earlier try
  ui.status(c.id, "downloading");
  try {
    return await download(c.url, dest, (g, t) => ui.progress(c.id, g, t), signal);
  } catch (e) {
    if (!c.fallback || signal.cancelled) throw e;
    ui.log(c.id, "first address failed, trying " + c.fallback);
    return download(c.fallback, dest, (g, t) => ui.progress(c.id, g, t), signal);
  }
}

async function installPython(L, c, ui, signal) {
  const pkg = await get(L, c, ui, signal);
  ui.status(c.id, "unpacking");
  const dir = path.dirname(L.python);
  rmrf(dir); fs.mkdirSync(dir, { recursive: true });
  await run(TAR, ["-xf", pkg, "-C", dir, "--strip-components=1", "tools"], {}, null, signal);
  if (!fs.existsSync(L.python)) throw new Error("the Python package did not contain python.exe");
  fs.rmSync(pkg, { force: true });
}

function pipEnv(L) {
  const env = { ...process.env, PYTHONIOENCODING: "utf-8", PYTHONNOUSERSITE: "1", PIP_DISABLE_PIP_VERSION_CHECK: "1",
                PIP_NO_WARN_SCRIPT_LOCATION: "1",
                // a 2 GB wheel on a flaky route: long read timeout, many retries, and (pip 25.1+) resume a cut download
                PIP_DEFAULT_TIMEOUT: "120", PIP_RETRIES: "10", PIP_RESUME_RETRIES: "20", PIP_CACHE_DIR: path.join(L.downloads, "pip") };
  // pip puts every wheel (up to 3 GB) through the temp folder, usually on C: - use the app's drive, the one checked for free space
  const tmp = path.join(L.downloads, "pip", "tmp");
  try { fs.mkdirSync(tmp, { recursive: true }); env.TEMP = env.TMP = tmp; } catch { /* the usual temp folder */ }
  delete env.PYTHONPATH; delete env.PYTHONHOME; delete env.PIP_USER; delete env.PIP_TARGET; delete env.PIP_PREFIX;
  return env;
}

async function installPackages(L, id, reqFile, stamp, ui, signal) {
  ui.status(id, "downloading");
  // pip prints "Collecting x", "Downloading x (2.9 GB)" and, with --progress-bar raw, "Progress <done> of <total>"
  let cur = "", done = 0, files = 0;
  const onLine = (l) => {
    let m;
    if ((m = l.match(/^Progress (\d+) of (\d+)/))) { ui.progress(id, Number(m[1]), Number(m[2]), cur); return; }
    if ((m = l.match(/^\s*Downloading (\S+)/))) { cur = m[1].split("/").pop(); files++; ui.log(id, l.trim()); return; }
    if ((m = l.match(/^Installing collected packages/))) { ui.status(id, "installing"); ui.progress(id, 0, 0, "unpacking into runtime\\python"); }
    if (/^(Collecting|Building|Preparing|Successfully|ERROR|WARNING)/.test(l.trim())) ui.log(id, l.trim());
  };
  for (let attempt = 1; ; attempt++) {                         // a dropped connection ("Read timed out") is retried; pip keeps what it has cached
    try {
      await run(L.python, ["-s", "-m", "pip", "install", "--progress-bar", "raw", "--no-input", "-r", reqFile],
                { cwd: L.root, env: pipEnv(L) }, onLine, signal);
      break;
    } catch (e) {
      const net = /ReadTimeout|Read timed out|ConnectionError|ConnectionReset|IncompleteRead|ProtocolError|Connection broken|timed out|Temporary failure|RemoteDisconnected/i.test(String(e && e.message || e));
      if ((signal && signal.cancelled) || !net || attempt >= 6) {
        if (net) e.message += "\n\nThe download keeps dropping. Download the .whl files named above in your browser (it can resume), then run:\n  runtime\\python\\python.exe -m pip install <file.whl>\nand press Download and install again.";
        throw e;
      }
      ui.log(id, "connection dropped - retrying (" + attempt + " of 5) ...");
      ui.status(id, "downloading");
      await new Promise((r) => setTimeout(r, 3000 * attempt));
    }
  }
  fs.writeFileSync(stamp, hashFile(reqFile));
}

async function installFfmpeg(L, c, ui, signal) {
  const zip = await get(L, c, ui, signal);
  ui.status(c.id, "unpacking");
  const tmp = path.join(L.downloads, "ffmpeg-unpack");
  rmrf(tmp);
  await unpack(L, zip, tmp, c.id, ui, signal);
  const top = fs.readdirSync(tmp).find((d) => fs.existsSync(path.join(tmp, d, "bin", "ffmpeg.exe")));
  if (!top) throw new Error("ffmpeg.exe was not in the download");
  const dst = path.dirname(L.ffmpeg);
  fs.mkdirSync(dst, { recursive: true });
  for (const f of ["ffmpeg.exe", "ffprobe.exe"]) fs.copyFileSync(path.join(tmp, top, "bin", f), path.join(dst, f));
  for (const f of ["LICENSE", "README.txt"]) {
    const s = path.join(tmp, top, f);
    if (fs.existsSync(s)) fs.copyFileSync(s, path.join(dst, f === "LICENSE" ? "LICENSE.txt" : f));
  }
  fs.writeFileSync(L.stampFf, c.file);
  rmrf(tmp); fs.rmSync(zip, { force: true });
}

async function installAvisynth(L, c, ui, signal) {
  const arc = await get(L, c, ui, signal);
  ui.status(c.id, "unpacking");
  const tmp = path.join(L.downloads, "avisynth-unpack");
  rmrf(tmp);
  await unpack(L, arc, tmp, c.id, ui, signal);
  const top = fs.readdirSync(tmp).find((d) => fs.existsSync(path.join(tmp, d, "x64", "AviSynth.dll")));
  if (!top) throw new Error("x64\\AviSynth.dll was not in the download");
  const dst = path.dirname(L.avisynth);
  rmrf(dst); fs.mkdirSync(dst, { recursive: true });
  fs.copyFileSync(path.join(tmp, top, "x64", "AviSynth.dll"), L.avisynth);
  fs.cpSync(path.join(tmp, top, "x64", "plugins"), path.join(dst, "plugins"), { recursive: true });
  for (const f of ["gpl.txt", "lgpl_for_used_libs.txt", "OFL.TXT"]) {
    const s = path.join(tmp, top, f);
    if (fs.existsSync(s)) fs.copyFileSync(s, path.join(dst, f));
  }
  rmrf(tmp); fs.rmSync(arc, { force: true });
}

async function installMkv(L, c, ui, signal) {
  const arc = await get(L, c, ui, signal);
  ui.status(c.id, "unpacking");
  const dst = path.dirname(L.mkvmerge);
  fs.mkdirSync(dst, { recursive: true });
  const tmp = path.join(L.downloads, "mkv-unpack");
  rmrf(tmp);
  await unpack(L, arc, tmp, c.id, ui, signal);
  const top = fs.readdirSync(tmp).find((d) => fs.existsSync(path.join(tmp, d, "mkvmerge.exe")));
  if (!top) { rmrf(tmp); throw new Error("mkvmerge.exe was not in the download"); }
  fs.copyFileSync(path.join(tmp, top, "mkvmerge.exe"), L.mkvmerge);
  const doc = path.join(tmp, top, "doc", "COPYING.txt");
  if (fs.existsSync(doc)) fs.copyFileSync(doc, path.join(dst, "COPYING.txt"));
  rmrf(tmp);
  fs.rmSync(arc, { force: true });
}

// installs every missing / outdated component (+ vsview when asked); ui = {status, progress, log}
async function install(root, { vsview = false, avisynth = false, gpu = null } = {}, ui, signal) {
  const L = layout(root);
  if (gpu && GPU_KINDS[gpu]) { fs.mkdirSync(L.rt, { recursive: true }); fs.writeFileSync(L.gpuChoice, gpu); }   // the card chosen in the window
  const st = Object.fromEntries(check(root).list.map((c) => [c.id, c.state]));
  const todo = COMPONENTS.filter((c) => st[c.id] !== "ok" && (c.required || (c.id === "vsview" && vsview) || (c.id === "avisynth" && avisynth)));
  const need = todo.reduce((a, c) => a + c.size, 0) * 1.6;      // download + unpacked
  fs.mkdirSync(L.rt, { recursive: true });
  if (freeBytes(L.rt) < need)
    throw new Error(`Not enough free space on this drive: about ${(need / 1e9).toFixed(0)} GB needed for the download and install.`);
  for (const c of todo) {
    if (signal.cancelled) throw new Error("cancelled");
    const t0 = Date.now();                                     // a running clock on the row: long steps never look frozen
    const tick = setInterval(() => ui.elapsed(c.id, Math.round((Date.now() - t0) / 1000)), 1000);
    try {
      if (c.id === "python") await installPython(L, c, ui, signal);
      else if (c.id === "packages") await installPackages(L, "packages", reqFor(L, gpuChoice(L)), L.stamp, ui, signal);
      else if (c.id === "ffmpeg") await installFfmpeg(L, c, ui, signal);
      else if (c.id === "mkvtoolnix") await installMkv(L, c, ui, signal);
      else if (c.id === "avisynth") await installAvisynth(L, c, ui, signal);
      else if (c.id === "vsview") await installPackages(L, "vsview", L.reqView, L.stampView, ui, signal);
      ui.status(c.id, "ok");
    } catch (e) {
      ui.status(c.id, "failed");
      throw e;
    } finally {
      clearInterval(tick);
    }
  }
  rmrf(path.join(L.downloads, "pip"));                         // the pip cache is only for retries
  try { if (!fs.readdirSync(L.downloads).length) rmrf(L.downloads); } catch {}
}

// the folder layout the app expects; made again if something was deleted (engines/ and temp/ are caches)
function syncLayout(root) {
  const made = [];
  for (const d of ["engines", "temp", "runtime"]) {
    const p = path.join(root, d);
    if (!fs.existsSync(p)) { fs.mkdirSync(p, { recursive: true }); made.push(d); }
  }
  const missing = ["core", "models", "app"].filter((d) => !fs.existsSync(path.join(root, d)));
  return { made, missing };
}

module.exports = { GPU_KINDS, check, install, syncLayout, layout, COMPONENTS, download, installAvisynth, installFfmpeg, installMkv };
