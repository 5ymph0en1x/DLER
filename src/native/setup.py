"""Rebuild the Windows x64 decoder from this directory."""
import sys
import hashlib
from pathlib import Path
import sysconfig

from setuptools import Extension, setup

if (sys.version_info[:2] != (3, 14) or sysconfig.get_platform() != "win-amd64"
        or not sysconfig.get_config_var("Py_GIL_DISABLED")):
    raise SystemExit("DLER requires free-threaded CPython 3.14t for Windows x64.")

decoder = Extension("yenc_turbo", sources=["yenc_turbo.cpp"],
                    extra_compile_args=["/O2", "/arch:AVX2"], language="c++")
sources = [Path("yenc_turbo.cpp"), Path(__file__)]
before = [hashlib.sha256(f.read_bytes()).hexdigest() for f in sources]
setup(name="yenc_turbo", version="3.0.1", ext_modules=[decoder])

if all(arg in sys.argv for arg in ("build_ext", "--inplace", "--force")):
    pyd = Path("yenc_turbo.cp314t-win_amd64.pyd")
    if before != [hashlib.sha256(f.read_bytes()).hexdigest() for f in sources]:
        raise SystemExit("Decoder source changed during compilation")
    stamp = Path("build/decoder.sha256")
    stamp.write_text("\n".join(before + [hashlib.sha256(pyd.read_bytes()).hexdigest()]), "ascii")
