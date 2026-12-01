AviSynth plugins and functions for the "AviSynth code" step
============================================================
The step runs your installed AviSynth+ (64-bit) inside EVA: its own plugin folders (plugins64+) work as they are.
Put more here if you like:
  * 64-bit AviSynth plugins (*.dll)  - loaded when a function of them is used
  * function files (*.avsi)          - imported
A whole collection can be copied in as it is (32-bit DLLs, runtime DLLs, .exe files and docs are ignored).

In the code, `last` is the picture of the chain. It is 8-bit by default (most AviSynth plugins, e.g. TComb or TDeint, need
that); the result is converted back to the chain's own format. To keep 10/16-bit, write the first line as
  # AviSynth script - keep bit depth
Needs AviSynth+ (64-bit): https://github.com/AviSynth/AviSynthPlus/releases

Deinterlacing or doing the IVTC in your script (TDeint, QTGMC, TFM/TDecimate, SRestore, ...): put the node in the Telecine & interlacing
group and switch on "do the IVTC myself". The script then gets the raw interlaced picture, and its frame rate is the export's rate.
