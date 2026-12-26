# DLER yEnc decoder

The source launcher and the Windows executable use `yenc_turbo.cp314t-win_amd64.pyd` from this directory. The decoder uses AVX2 and targets free-threaded CPython 3.14t.

## Build the executable

Close DLER and run `.\build.bat` from the repository root. This always rebuilds the decoder from `yenc_turbo.cpp` with the x64 MSVC toolchain and checks it before packaging. The [build guide](../../BUILD.md) lists the prerequisites and explains the local freshness check.

## Rebuild only the decoder

For a source run, open a Visual Studio x64 Developer PowerShell in the repository root with the [build environment](../../BUILD.md) already installed.

```powershell
Push-Location src\native
try {
    ..\..\.venv\Scripts\python.exe setup.py build_ext --inplace --force
    if ($LASTEXITCODE -ne 0) { throw "Native build failed" }
    ..\..\.venv\Scripts\python.exe -B -c "import sys, yenc_turbo; assert yenc_turbo.has_avx2() and not sys._is_gil_enabled()"
    if ($LASTEXITCODE -ne 0) { throw "Decoder check failed" }
} finally {
    Pop-Location
}
```
