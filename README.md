# EVA toolkit v0.46 alpha

Restores NTSC and PAL DVD video, other video files and still images: anime, cartoons and live action.
A Windows desktop app (Electron front-end, Python + VapourSynth engine, PyTorch / TensorRT networks).

![EVA toolkit](docs/guide/g02-opened.png)

**New here? Read the [easy guide](docs/guide/GUIDE.md)** (with pictures) or the **[wiki](../../wiki)**.

## Download and run

1. Download **`EVAtoolkit-v0.46-alpha.zip`** from [Releases](../../releases) (about 0.5 GB).
2. Unpack it anywhere: another drive or a USB disk is fine.
3. Start **`EVA toolkit.exe`**.
4. **First start:** the *Dependencies* window installs what the engine needs with one click, into `runtime\` next to
   the app: Python 3.12, PyTorch (CUDA 13 for NVIDIA; the window asks which graphics card you have and picks the AMD / Intel set for those), TensorRT (NVIDIA), VapourSynth, ffmpeg and MKVToolNix. That is about
   **5.5 GB download, 9 GB on disk**, from their official download sites. Nothing is installed outside the folder:
   no registry, no PATH, no admin rights. Then press *Start EVA toolkit*.

The folder stays portable: move or copy it any time. The app updates itself: when there is a newer version it asks, and **Update now** closes the app and a small updater window with a progress bar installs it and starts it again (*Settings → Updates*). From v0.4 on most updates are a few MB.
Optional: `Self-test.bat` checks every stage on test footage it makes itself.

### Needs

* Windows 10 / 11, 64-bit, internet for the first start.
* An **NVIDIA GPU** with a current driver (RTX 20-series or newer recommended): fastest, runs everything through TensorRT.
  **AMD and Intel GPUs** run the models through DirectML (Settings → Engine). Slower than TensorRT, and DUAL models need an NVIDIA GPU.
  Without a GPU the neural stages run on the CPU and are very slow.
* About 10 GB of free disk space, more for the work folders of long episodes.

## What it does

* **Inverse telecine** (VFR / CFR), **60p deinterlace** for tape-shot video, and PAL field matching or deinterlacing.
  Progressive sources (23.976p to 60p, HD files) are recognised from the picture and keep their own frame rate.
  One **Analyze** button decides it all.
* **Dot crawl and rainbows**, **MPEG blocking**, **halos / ringing**, **colour bleed and shift** (RepairNet, HaloNet,
  ChromaNet, BlockNet, FieldNet), clean white / black, and a **temporal stabilizer** (Universal) that steadies flicker,
  boil and line wobble without dragging cuts, fades or flashes into the next frame.
* **Colour** like a grading page: scopes, wheels, curves, LUTs and **adjustment layers on the Timeline**, with
  **Auto colour** and **Auto white balance**.
* **A Timeline editor**: razor, ripple, cut parts out, run any step or filter on only a range, adjustment layers.
* **A library of 450+ filters** (VapourSynth plugins, vs-jetpack, the app's own stages, your own code) and
  **AI models** (`.onnx`, `.pth`, `.safetensors`) with a **model library** that keeps, shows, builds and deletes
  their TensorRT engines.
* Encode (x264 / x265 / SVT-AV1 / NVENC / ProRes / FFV1 / UT Video) and mux with all audio and subtitle tracks, a
  sound **and picture** sync check, and cuts joined exactly. Stills are saved as 16-bit PNG.
* Opens `.iso` images, `VIDEO_TS` folders and Blu-ray `BDMV` folders directly. Damaged discs: undecodable frames are
  found in seconds and replaced.

## New in v0.46 alpha

* **AMD and Intel graphics cards.** A new **DirectML** engine next to PyTorch and TensorRT (*Settings → Engine*, with a picker for which card to use). The Dependencies window has a *Graphics card* choice and installs the matching package set: NVIDIA (CUDA + TensorRT), AMD / Intel (DirectML) or AMD ROCm. Tested with DirectML on a Radeon; the ROCm package list is **untested on real hardware**. TensorRT and DUAL stay NVIDIA-only.
* **Dependencies moved into Settings** (*Settings → Dependencies*), out of the Help menu.
* **The version is typed in one place** (`app/package.json`); every title, the Dependencies window and the README of the zip read it, and the self-test fails on a stale number.
* **Engine picture size**: the *Picture size to build for* row in Engine settings now accepts typing normally; a build for a size other than the video's is kept as its own engine.
* **Fix**: a failed export now says which tool failed and with what exit code.

## New in v0.45 alpha

* **DUAL models build their own TensorRT engines.** The DUAL converter (`dual-convert`, MIT) is now **bundled** and runs with EVA's own Python: add the `.safetensors` checkpoint and the engine is built like any other model's (no separate install). The build shows progress and **Stop works**. A DUAL `.onnx` exported by dual-convert can not be used (it holds custom plugins): add the `.safetensors`, or a ready `.engine` with its `.json`.
* **Picture size to build for** (*Engine settings*): build an engine for *this video* or for *your own size* (W x H).
* **Colour tab** reworked (the Colour step UI and the Auto colour findings).

## New in v0.44 alpha

* **The Add window is rebuilt.** Two tabs, **Filters** and **Models**, one search box. Rows with a single *+ Add*; the details (what it does, settings, code) open inside the row. Filters: *Suggested* for the place they go, *Favorites*, *Recent* and eight task groups. Models: library, groups and scale in the left column, the engine state on every row. It stays inside the app window and double-clicking its title bar puts it back at the default size. Every filter you add from *+ Add a filter* becomes a step of its own.
* **One TensorRT engine builder for every model** (`core/trtbuild.py`). A timing cache per model, GPU and TensorRT version (`engines\timing\`) makes the second build, a retry or another picture size faster. A failed build now says why (for example a layer that needs more scratch memory than the workspace) instead of "engine build failed". **Stop** is a cancel: no retry with another precision. A damaged engine file is deleted and built again. The workspace default is now *auto* (TensorRT's own limit, up to what the GPU has): a fixed 4 GB was too little for big models. New in the engine command: `--sparsity=enable`, `--tilingOptimizationLevel=N`, `--memPoolSize=workspace:0M`.
* **Fix: fp16 engines of some ONNX models could not be built** (a Float input next to a Half weight in attention layers, as in the DUAL models: TensorRT refused the whole file and the app fell back to fp32). The conversion now repairs those. When the fp32 reference for the accuracy check does not fit in the GPU's memory, the fp16 engine is used and the log says that it was not checked.
* **DUAL models** (`.safetensors` checkpoints and `dual-convert` engines): recognised, built per picture size and run through TensorRT (DUAL routing in the engine dialog). (From v0.45 the converter is bundled.) A DUAL ONNX model also builds through the normal engine path; its output matches the PyTorch model (0.77 % relative difference at 1440x1080, fp16).
* **Filtering list.** Each filter step is one compact card: name with a subtitle, kind badge, on/off, **Duplicate**, **Delete**, and a ⋯ menu (rename, description, save, export). Any number of steps can be open at once. *Applies to* is laid out in two aligned columns. A code step shows its last line of code as the subtitle and an *Apply* chip only while there is something to apply.
* **Fix: a Repair step set to *Ranges* changed the picture outside its ranges** (the Colour step always re-sites the chroma, so skipping it was not the same as "off"; Before moved with it). *+ Range* with no video open now says so instead of doing nothing.
* **Removed: Stain fill** (it did not work properly).
* **Large files and downloads** ([#2](../../issues/2)): the PyTorch download retries and resumes on a slow connection (the installer shows the manual `.whl` way if it still fails); the first index of a very large video reports progress, and its frame times come from one pass over the packets.

## New in v0.43 alpha

* **AviSynth code step.** Add an *AviSynth code* node (Add a filter) and write a normal AviSynth script in it: comments, variables, `return`,
  your own plugins and `.avsi` functions (put them in `my_filters\avisynth`). `last` is the picture of the chain. It runs in the real
  64-bit AviSynth+ inside EVA (no helper process; 8 to 16 bit pictures, gray and planar RGB pass through). Scripts that deinterlace or
  IVTC (TDeint, QTGMC, TFM, SRestore ...) go in the *Telecine & interlacing* group with **do the IVTC myself** on.
  AviSynth+ itself: use the one installed on the PC, or tick **Also download AviSynth+** in the Dependencies window (19 MB, portable, nothing
  installed system-wide).
* **Fix: the Dependencies window failed on some Windows 10 builds** ("tar.exe: LZMA codec is unsupported" for ffmpeg and MKVToolNix,
  [#1](../../issues/1)). Windows' own `tar` cannot read `.7z` there; EVA now uses an installed 7-Zip or downloads 7-Zip's small official
  extractor (0.6 MB, checksum-verified) and carries on.
* **Fix: fft3dfilter and composite did not load on a PC without FFTW** (self-test failure in the same report). EVA now ships FFTW and the
  Visual C++ runtime next to its plugins (`my_filters\plugins\_libs`).
* **Fix: a custom code node inside a filter group did not run at all.** Found while testing the AviSynth node.
* **Ctrl+Z / Ctrl+Y** (also Ctrl+Shift+Z) in every node's code box, its description and the Script editor.
* **Fixes:** a preview error in the status bar goes away when the preview works again; *Preview in vsview* no longer stops when the VFR
  analysis is not finished (it shows constant frame rate timing then).

## New in v0.42 alpha

* **The filter list opens at once.** It used to run the ~45 s compatibility test of every filter each time the library was opened; the saved results
  were never recognised as current once the extra plugins were added. Now: 0.2 s.
* **TensorRT's "logger differs from one already registered" notice** (harmless, from TemporalFix AI and the upscaler engines sharing a process) no longer fills the log.
* **Script window**: loading another script, *Rebuild from settings* or opening a new source clears the old error mark, Check message and preview-to-line chip.
  Manual scripting (edit, Check, preview to a line, outside .vpy scripts, export with either) was tested end to end on a real DVD title.

## New in v0.41 alpha

* **TemporalFix AI on the vs-mlrt plugin**: it now runs through the `vapoursynth-mlrt-trt` plugin from PyPI (VapourSynth API 4) with two CUDA
  streams and CUDA graphs, instead of a Python round trip on every frame: 195 to 265 fps on the engine alone (720x480), identical output.
  Thanks to the reader who pointed out that the PyPI build is current. The Dependencies window installs the plugin on the first start after the update.
* **Automatic builds**: pushing a tag builds the portable zip and the small code-only update zip on GitHub and publishes the release.

## New in v0.4 alpha

* **Updater window**: *Update now* closes EVA toolkit and **EVA updater** shows a progress bar, downloads (a small code-only zip when only the program
  changed, the full zip otherwise), installs over the folder and restarts the app. Cancel or an error brings the old version back.
* **Model library**: a table with an engine badge per model, groups, favorites, recently used, a 1x / 2x filter, sort, one Files choice per model
  and tabs (Overview, Files, Engines, Groups). Both libraries are floating panels you can resize, move and **pop out into a window of their own**;
  click the name of a filter or model in the chain to **replace** it.
* **A new window**: *Filtering → Colour → Deliver* over a Timeline, Media / Presets on the left, a live script beside
  the steps. Everything on one screen.
* **Delete or add steps**: every built-in step has a ✕, **Delete all steps** starts empty, **+ Add a filter** builds your
  own chain. A deleted step does nothing; filters placed after it still run.
* **The filter library** (over 450): searchable, categorised, with before / after of the current frame and the script
  of every filter. **75 more VapourSynth plugins** are in it (bm3d, cas, dedot, dotkill, fmtconv, removegrain, eedi3,
  descale, chromanr, ttempsmooth, zboxblur…), each one load-tested, plus three stabilizers (**Stab**, **Steady camera**,
  **Stab, repeated**) built on MVTools' Depan functions.
* **Models**: compact AI model nodes you can drag by the whole header, a **model library** per model (list / pick /
  edit / build / delete engines, with a build progress bar), and **upscale models by [evana01](https://huggingface.co/evana01)**
  in the zip (`models\upscale`: 2xGTv6-cel, 2xGTv5-cel, 2xGTv5-digipaint, 2xGTv4, 2xGTv4.5, 1xGTv4.5s as dynamic ONNX; non-commercial).
* **Timeline**: razor / cut / ripple, ranges of 1/30 of the episode by default, colour layers and LUT layers, jumps
  held exactly, picture-vs-sound check.
* **Analyze** and **Auto** everywhere; a rebuilt IVTC with a truth benchmark; a faster damaged-frame scan (a disc
  that took an hour to analyse now takes two minutes); auto-update; progressive-source detection.
* **Reliability**: a persistent log, **Help → Report a problem**, auto-save of your settings per source, Reload.
* Faster opening, previews, frame stepping and stabilizer.

## Source layout

| Folder | What |
|---|---|
| `app/` | Electron front-end (`main.js`, `deps.js` = the Dependencies installer, `update.js`, `renderer/`) |
| `core/` | the engine: `server.py` (backend), `runner.py` (probe / export / mux), `vsgraph.py` (processing chain), `blocks.py` (filter library), networks; `requirements.txt` = exact package versions |
| `models/` | trained network weights (+ the network code some need) and `upscale/` (evana01's models) |
| `my_filters/` | examples of your own filters (`stabilizers.py` is one); plugin `.dll`s go in `my_filters\plugins` |
| `docs/guide/` | the easy guide and its pictures |
| `tools/` | `selftest.py`, `build_portable.py` (makes the release folder + zip), `launcher.cs` (`EVA toolkit.exe`), `make_icon.py` |

### Run from source

```powershell
cd app
npm install
cd ..
python -m pip install -r core\requirements.txt
app\node_modules\electron\dist\electron.exe app
```

Python 3.12 is needed; ffmpeg (a *full* build, with the DVD-Video reader) and `mkvmerge` must be on PATH or in
`runtime\ffmpeg\` and `runtime\mkvtoolnix\`. The 75 extra VapourSynth plugins are only in the release zip (they are
large binaries): drop your own `.dll` plugins into `my_filters\plugins`.

### Build the release

```powershell
python tools\build_portable.py dist\EVAtoolkit-v0.46-alpha --zip
```

## Credits

* **TemporalFix AI and classic**: [vs_temporalfix](https://github.com/pifroggi/vs_temporalfix) by **pifroggi**. Its trained models and its classic filter
  are what the stabilizer's *TemporalFix AI* and *TemporalFix classic* methods run (EVA toolkit builds the TensorRT engine and runs it through the
  vs-mlrt plugin; see `core/trt_temporalfix.py`). Please star and support the original.

## Licence

EVA toolkit is free software under the **MIT License** (see `LICENSE`).
The release zip also contains other people's work, each under its own licence: the VapourSynth plugins in
`my_filters\plugins` (sources and hashes in `_sources.json`), NeuFlow v2 (`models\neuflow\LICENSE`) and the upscale
models by evana01 (`models\upscale\README.txt`: CC BY-NC / CC BY-NC-ND, non-commercial).
