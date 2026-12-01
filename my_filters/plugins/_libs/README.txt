Libraries that some of the VapourSynth plugins in the folder above need (found through PATH, which EVA toolkit sets for its engine):
  libfftw3f-3.dll  FFTW 3 (single precision) - fft3dfilter.dll, composite.dll        (GPL, https://www.fftw.org)
  msvcp140.dll     Microsoft Visual C++ runtime (redistributable) - fft3dfilter.dll
Without them those plugins fail to load on a Windows that has no FFTW / Visual C++ runtime installed.
