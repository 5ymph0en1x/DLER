"""Rebuild the Windows x64 decoder from this directory."""
import sys
import sysconfig

from setuptools import Extension, setup

if (sys.version_info[:2] != (3, 14) or sysconfig.get_platform() != "win-amd64"
        or not sysconfig.get_config_var("Py_GIL_DISABLED")):
    raise SystemExit("DLER requires free-threaded CPython 3.14t for Windows x64.")

decoder = Extension("yenc_turbo", sources=["yenc_turbo.cpp"],
                    extra_compile_args=["/O2", "/arch:AVX2"], language="c++")
setup(name="yenc_turbo", version="3.0.0", ext_modules=[decoder])
