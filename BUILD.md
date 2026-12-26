# Build DLER v3.0.1

DLER targets Windows x64 with AVX2 and free-threaded CPython 3.14t. The standalone `DLER.exe` includes the interpreter, decoder and archive tools.

## Prerequisites for building from source

- [uv](https://docs.astral.sh/uv/) on your PATH
- Microsoft Visual Studio or Build Tools with **Desktop development with C++**, the x64 compiler and a Windows SDK. Every build uses MSVC to compile the native decoder. The first dependency installation may also compile `pycryptodomex` locally.

## Build and run

Open PowerShell in the repository root and run

```powershell
.\build.bat
```

[build.bat](build.bat) detects the x64 toolchain with `vswhere`, prepares `.venv` using [uv.lock](uv.lock), recompiles the native decoder with `--force`, checks AVX2 support and the disabled GIL, then runs [PyInstaller](DLER.spec). If the compiler is installed in a custom location, run the same command from a Visual Studio x64 developer prompt.

Close any running copy before rebuilding. The output is **`dist\DLER.exe`**. This file is ignored by Git and can be distributed separately. It reads the current user's configuration from `%USERPROFILE%\.dler\config.json`.

To run the application directly from the same environment after the build, use

```powershell
.\.venv\Scripts\python.exe -B main.py
```

## Native decoder

Always use `build.bat` for a release build. The native build records SHA-256 digests of `yenc_turbo.cpp`, `setup.py` and the compiled module in `src/native/build/decoder.sha256`. The local stamp is ignored by Git. The PyInstaller specification checks all three inputs and refuses to package a missing or stale build. Run `build.bat` again after changing any of them.

Both the source launcher and PyInstaller use [one copy of the decoder](src/native/README.md) in `src\native`. Its `cp314t` suffix identifies the Python ABI and must remain part of the filename.

## Updating dependencies

Edit [pyproject.toml](pyproject.toml), run `uv lock --python 3.14t` and rebuild. Verify that native dependencies imported by the download engine leave the GIL disabled.
