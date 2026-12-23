# EVA toolkit

Restores DVDs, laserdisc and tape captures, other video files and still images: anime, cartoons and live action.
A free Windows app. Open a disc, press a few **Auto** buttons, compare before and after, export.

**[Download](../../releases/latest)** · **[Guide with pictures](../../wiki/Guide)** · **[Wiki](../../wiki)** · **[What is new](../../releases)**

![The EVA toolkit window with a DVD open](docs/guide/g02-opened.png)

## What it repairs

![Before and after, enlarged](docs/guide/before-after.png)

| You see | The step that fixes it |
|---|---|
| Combing on moving edges, juddering pans | **Telecine & interlacing**: NTSC film, true 30p and 60p parts, PAL |
| Crawling dots on edges, rainbow colours on fine lines | **Composite artifacts** |
| Blocks and noise around lines | **Compression** |
| Bright or dark rims beside outlines | **Halos** |
| Colour beside the lines, smeared colour | **Colour alignment** |
| Flicker, boiling, wobbling lines | **Temporal stabilizer** |
| Jitter, dropouts and noise patterns of laserdisc and tape | [Laserdisc and tape](../../wiki/Laserdisc-and-tape) tools |
| Washed-out picture, colour cast | the **Colour** page |

*The pictures on this page show a drawn test clip with typical DVD faults, not a film.*

## What else it does

* **Your own AI models.** Add almost any `.onnx`, `.pth`, `.safetensors`, `.pt` or `.ckpt` picture model. The app checks each
  file, measures up to eight speed and precision options on your own video, and you choose.
  [More](../../wiki/AI-models-and-engines)
* **450+ filters** from VapourSynth plugins, vs-jetpack and AviSynth, or a few lines of your own code, at any place in the chain.
* **A timeline** to cut, and to run any step on one part of the video only.
* **Colour grading** with wheels, curves, LUTs, adjustment layers and scopes.
* **Export** with x264, x265, AV1, NVENC, ProRes or lossless. All sound tracks, subtitles and chapters are kept, and sound sync
  is checked in the finished file.
* **For scripts:** every repair is also a Python function, `import eva`, for any VapourSynth script.
  [More](../../wiki/EVA-in-your-own-scripts)

![The Models window with measured options](docs/guide/g09-models.png)

## Install

1. Download the big `EVAtoolkit-….zip` from the [latest release](../../releases/latest) and unpack it anywhere.
2. Start **`EVA toolkit.exe`**.
3. The first start opens the *Dependencies* window. One click downloads what the engine needs (Python, PyTorch, VapourSynth,
   ffmpeg, MKVToolNix) from the official sites into the app's own folder: about 5.5 GB for NVIDIA cards, less for AMD and Intel.

Nothing is installed into Windows and no admin rights are needed. To remove the app, delete the folder. It updates itself when
you say yes.

| | |
|---|---|
| Windows | 10 or 11, 64-bit |
| NVIDIA | GeForce GTX 16 / RTX 20 or newer, driver 580 or newer. Fastest, with TensorRT |
| AMD, Intel, older NVIDIA | through DirectML. Slower |
| No graphics card | works, but the AI steps are very slow |
| Disk | about 10 GB, and room for work files |

Something doesn't work? See [Troubleshooting](../../wiki/Troubleshooting) or open an [issue](../../issues).

## Source code

`app/` is the window (Electron), `core/` the engine (Python and VapourSynth), `models/` the networks, `tools/` the self-test and
the release build. How to run it from source and build a release: [Building from source](../../wiki/Building-from-source).

## Credits

* **TemporalFix AI and classic**: [vs_temporalfix](https://github.com/pifroggi/vs_temporalfix) by **pifroggi**. The stabilizer's two
  *TemporalFix* methods run its trained models and its classic filter. Please star and support the original.
* **Film grain**: [GrainSynth](https://github.com/bendelmusic/misc/releases/tag/filter) by **bendel**. The two grain
  models in `models/grain` are bendel's work, included with bendel's permission.
* **Upscale models** in `models/upscale` by [evana01](https://huggingface.co/evana01).
* [VapourSynth](https://www.vapoursynth.com), [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack), ffmpeg,
  MKVToolNix, PyTorch, TensorRT, ONNX Runtime, and the authors of every plugin in `my_filters/plugins` (sources in `_sources.json`).

## Licence

EVA toolkit is free software under the **MIT License** (see [LICENSE](LICENSE)). The release also contains other people's work, each
under its own licence: the VapourSynth plugins in `my_filters/plugins`, bendel's grain models (`models/grain`, with permission), and evana01's upscale
models (`models/upscale/README.txt`: CC BY-NC / CC BY-NC-ND, **non-commercial**).
