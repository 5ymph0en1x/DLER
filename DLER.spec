# -*- mode: python ; coding: utf-8 -*-
"""DLER single-file Windows x64 build for CPython 3.14t."""
import sys
import hashlib
import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

if (sys.version_info[:2] != (3, 14) or sysconfig.get_platform() != "win-amd64"
        or not sysconfig.get_config_var("Py_GIL_DISABLED") or sys._is_gil_enabled()):
    raise SystemExit("DLER requires free-threaded CPython 3.14t for Windows x64.")

decoder = Path("src/native/yenc_turbo.cp314t-win_amd64.pyd")
if not decoder.is_file():
    raise SystemExit(f"Missing native decoder: {decoder}")

stamp = decoder.parent / "build" / "decoder.sha256"
inputs = [decoder.with_name("yenc_turbo.cpp"), decoder.with_name("setup.py"), decoder]
if not stamp.is_file() or stamp.read_text("ascii").split() != [
        hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs]:
    raise SystemExit("Native decoder missing or stale. Use build.bat to rebuild DLER.")

dnd_datas, dnd_binaries, dnd_hiddenimports = collect_all('tkinterdnd2')
src_hiddenimports = collect_submodules('src')
pystray_hiddenimports = collect_submodules('pystray')

hiddenimports = [
    'PIL',
    'PIL.Image',
    'PIL.ImageTk',
] + src_hiddenimports + dnd_hiddenimports + pystray_hiddenimports

excludes = [
    'torch', 'tensorflow', 'scipy', 'matplotlib', 'pandas',
    'PySide6', 'PyQt5', 'PyQt6', 'pyqtgraph',
    'IPython', 'jupyter', 'pytest', 'opencv', 'cv2',
    'cupy', 'cupy_backends', 'cupyx', 'fastrlock',
    # Keep extensions that would re-enable the GIL out of the worker.
    'psutil', 'orjson', 'lxml',
    # The native decoder is always in this build (checked above and at start-up):
    # the NumPy fallback of core/turbo_yenc.py can never run here.
    'numpy',
    # Pillow's AVIF codec: the interface only reads its own PNG and ICO.
    'PIL._avif', 'PIL.AvifImagePlugin',
]

a = Analysis(
    ['main.py'],
    pathex=['.', 'src'],
    binaries=[
        (str(decoder), 'src/native'),
        ('tools/7z.exe', 'tools'),
        ('tools/7z.dll', 'tools'),
        ('tools/par2.exe', 'tools'),        # par2cmdline-turbo 1.5.0 (GPL-2.0+), used by default
        ('tools/par2j64.exe', 'tools'),     # MultiPar, fallback
        ('tools/UnRAR64.dll', 'tools'),
    ] + dnd_binaries,
    datas=[
        ('logo.png', '.'),
        ('logo.ico', '.'),
    ] + dnd_datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='DLER',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['logo.ico'],
    version='version_info.py',
)
