// EVA toolkit - updates: the latest GitHub release of the app, downloaded and installed over this portable folder.
// Check: one public request to api.github.com (no account, nothing about the user is sent). Install: the release zip
// is unpacked into update\staged, checked, and copied over the app folder by a small script once the app has closed
// (it only adds and replaces files: runtime\python, engines\, temp\, settings.json and your own filters stay).
const { net } = require("electron");
const fs = require("fs");
const path = require("path");

const REPO = "EVA0111/EVA-toolkit";                     // renamed from DVDRestore (GitHub redirects the old name)
const API = `https://api.github.com/repos/${REPO}/releases/latest`;

// versions are counted as decimals, as the releases are numbered: 0.15 < 0.2 < 0.25 < 0.3 (then a patch number)
function parseVer(s) {
  const m = String(s || "").match(/(\d+)\.(\d+)(?:\.(\d+))?/);
  return m ? [parseFloat(`${m[1]}.${m[2]}`), Number(m[3] || 0)] : null;
}
function isNewer(latest, current) {
  const a = parseVer(latest), b = parseVer(current);
  if (!a || !b) return false;
  return a[0] > b[0] + 1e-9 || (Math.abs(a[0] - b[0]) < 1e-9 && a[1] > b[1]);
}
const pretty = (v) => { const p = parseVer(v); return p ? `v${p[0]}${p[1] ? "." + p[1] : ""}` : String(v); };

function getJSON(url, version) {
  return new Promise((resolve, reject) => {
    const req = net.request({ url, redirect: "follow" });
    req.setHeader("User-Agent", `EVAtoolkit/${version}`);
    req.setHeader("Accept", "application/vnd.github+json");
    let body = "";
    req.on("response", (res) => {
      res.on("data", (b) => { body += b; });
      res.on("end", () => {
        if (res.statusCode === 404) return reject(new Error("no release published yet"));
        if (res.statusCode >= 400) return reject(new Error(`GitHub answered HTTP ${res.statusCode}`));
        try { resolve(JSON.parse(body)); } catch (e) { reject(e); }
      });
      res.on("error", reject);
    });
    req.on("error", reject);
    req.end();
  });
}

async function check(current, base) {
  const r = await getJSON(API, current);
  const zips = (r.assets || []).filter((a) => /\.zip$/i.test(a.name));
  const code = zips.find((a) => /-code-b([\w.]+)\.zip$/i.test(a.name) && a.name.match(/-code-b([\w.]+)\.zip$/i)[1] === String(base || ""));
  const full = zips.find((a) => !/-code-b[\w.]+\.zip$/i.test(a.name));
  const zip = code || full;                                // same base: the small code update (a few MB); else the full zip
  return {
    kind: code ? "code" : "full",
    current: pretty(current), latest: pretty(r.tag_name), tag: r.tag_name, name: r.name || r.tag_name,
    newer: isNewer(r.tag_name, current) && !r.draft, notes: String(r.body || "").slice(0, 4000), page: r.html_url,
    asset: zip ? { name: zip.name, url: zip.browser_download_url, size: zip.size } : null,
  };
}

module.exports = { check, isNewer, parseVer };
