@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "UV_PROJECT_ENVIRONMENT=.venv"
set "PYTHONPATH="
set "PYTHONDONTWRITEBYTECODE=1"
setlocal
rem Use the x64 toolchain for dependencies and a fresh native decoder.
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" call :load_msvc
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" set "DISTUTILS_USE_SDK=1"
uv sync --locked --python 3.14t --extra build || exit /b 1
where cl.exe >nul 2>nul || (
    echo Install the Visual Studio x64 C++ build tools and Windows SDK.
    exit /b 1
)
pushd src\native || exit /b 1
"..\..\.venv\Scripts\python.exe" -B setup.py build_ext --inplace --force
set "NATIVE_RC=%ERRORLEVEL%"
popd
if not "%NATIVE_RC%"=="0" exit /b 1
endlocal
rem Resolve libraries from Windows and the Python environment only.
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem"
".venv\Scripts\python.exe" -B -c "import sys; from src.core.turbo_yenc import _native; assert _native and _native.has_avx2() and not sys._is_gil_enabled(), 'Check the native decoder and Python 3.14t'" || exit /b 1
".venv\Scripts\python.exe" -B -m PyInstaller --noconfirm --workpath build\pyinstaller DLER.spec || exit /b 1
echo DLER built in dist\DLER.exe
exit /b 0

:load_msvc
set "FINDER=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%FINDER%" exit /b 0
for /f "usebackq delims=" %%V in (`"%FINDER%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    if exist "%%V\VC\Auxiliary\Build\vcvars64.bat" call "%%V\VC\Auxiliary\Build\vcvars64.bat"
)
exit /b 0
