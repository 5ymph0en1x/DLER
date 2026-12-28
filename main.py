#!/usr/bin/env python3
"""
DLER desktop application
==============================

Entry point of the window (src/gui): logging, single instance, start-up options.
"""

import sys
import os
from pathlib import Path

# Determine if we're running as a PyInstaller bundle
IS_FROZEN = getattr(sys, 'frozen', False)

if IS_FROZEN:
    BUNDLE_DIR = Path(sys._MEIPASS)
    if str(BUNDLE_DIR) not in sys.path:
        sys.path.insert(0, str(BUNDLE_DIR))
else:
    SCRIPT_DIR = Path(__file__).parent
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))


def log_handler(log_dir: Path):
    """The application log: dler.log, 5 MiB at most, three older generations
    kept. Only this process writes to it (single instance; the workers have no
    log file), so the rotation's rename never meets another open handle."""
    import logging.handlers

    handler = logging.handlers.RotatingFileHandler(
        Path(log_dir) / "dler.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    return handler


def check_decoder() -> None:
    """Without a decoder every article would fail one by one: stop at start-up
    with the reason instead (a processor without AVX2 for an AVX2 build, a
    damaged install)."""
    from src.core import turbo_yenc

    if not (turbo_yenc.NATIVE_AVAILABLE or turbo_yenc.HAS_NUMPY):
        raise RuntimeError(turbo_yenc.NATIVE_ERROR or "The yEnc decoder is missing from this build.")


def setup_logging() -> None:
    """Configure logging for the application."""
    import logging

    log_dir = Path.home() / ".dler" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    try:
        file_handler = log_handler(log_dir)

        logging.basicConfig(
            level=logging.INFO,
            handlers=[file_handler]
        )
    except Exception as e:
        print(f"Warning: Could not setup file logging: {e}")


def main() -> int:
    """Main entry point for TKinter GUI."""
    from src import __version__

    if not IS_FROZEN:
        import sysconfig
        if (sys.platform != "win32" or sys.version_info[:2] != (3, 14)
                or sysconfig.get_platform() != "win-amd64"
                or not sysconfig.get_config_var("Py_GIL_DISABLED")
                or sys._is_gil_enabled()):
            raise SystemExit("DLER requires free-threaded CPython 3.14t for Windows x64. See BUILD.md.")
    from src.utils.instance import Instance
    with Instance() as instance:
        if not instance.primary:
            return 0
        return _run(instance, __version__)


def _run(instance, version: str) -> int:
    setup_logging()

    import logging
    logger = logging.getLogger(__name__)
    logger.info("DLER v%s starting...", version)

    # Check for --minimized command line argument
    start_minimized = '--minimized' in sys.argv

    try:
        check_decoder()

        # Ensure config directories exist
        from src.utils.config import load_config, ensure_directories
        config = load_config()
        ensure_directories(config)

        # Also check config for start_minimized setting
        if config.ui.start_minimized and not start_minimized:
            start_minimized = True
            logger.info("Starting minimized (from config)")
        elif start_minimized:
            logger.info("Starting minimized (from command line)")

        logger.info("Configuration loaded, launching TKinter GUI...")

        # Import and run TKinter app
        from src.gui.tkinter_app import DLERApp
        app = DLERApp(start_minimized=start_minimized)
        instance.check(app)
        app.run()

        return 0

    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()

        # Show error dialog
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "DLER Error",
                f"Fatal error starting DLER:\n\n{e}\n\nCheck logs at:\n{Path.home() / '.dler' / 'logs'}"
            )
        except:
            pass
        return 1


if __name__ == "__main__":
    # CRITICAL for frozen (PyInstaller) builds that use multiprocessing with the
    # 'spawn' start method: each child re-launches this exe, and freeze_support()
    # makes it run the worker function instead of re-starting the whole GUI.
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
