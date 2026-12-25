"""Run a PAR2 tool and read its answer correctly.

Two command-line families exist and they are NOT compatible:

* ``par2cmdline-turbo`` (``tools/par2.exe``, default tool): ``v`` / ``r`` commands, ``-t<N> -T<N> -m<N>`` options, small
  integer exit codes. Plain ``par2cmdline`` shares the commands and codes.
* MultiPar's ``par2j`` / ``par2j64`` (kept as a fallback): ``v`` / ``r``
  commands, ``/``-style options, bit-flag exit codes.

``-T`` (files hashed in parallel) is what speeds a verification up, more
threads than a quarter of the logical processors slow a repair down, and a
memory limit well under what a single pass needs is faster as long as the data
stays in the Windows cache (the working set then fits the processor cache).
See ``tune_par2``.

par2cmdline exit codes (checked against turbo 1.5.0): 0 = set complete, or
repaired; 1 = damaged but repairable (verify); 2 = not repairable; 3 = bad
arguments; 4 = no usable PAR2 data; 5 = repair failed; 6-8 = I/O, logic,
memory errors.

par2j exit codes, measured against par2j64 1.3.3.5 on real recovery sets:

    0    all files complete
    16   repaired successfully (data rebuilt and/or misnamed files renamed back)
    36   verify: only renames needed          (4 | 32)
    132  verify: damaged, repair is possible  (4 | 128)
    12   not enough recovery slices           (4 | 8)
    1    usage / fatal error (bad option, no valid PAR2 file)

i.e. bit 4 = "set is not complete", bit 8 = "cannot be repaired".
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

_PAR2J_INCOMPLETE = 0x04
_PAR2J_UNREPAIRABLE = 0x08
_PAR2J_REPAIRED = 16
_PAR2J_PAR_INCOMPLETE = 256     # additive flag: a recovery (.par2) file is damaged


def is_multipar(par2_exe: str) -> bool:
    """True when ``par2_exe`` is MultiPar's par2j (by executable name)."""
    return Path(par2_exe).name.lower().startswith("par2j")


_FLAVORS: dict = {}
_FLAVOR_LOCK = threading.Lock()


def par2_flavor(par2_exe: str) -> str:
    """"multipar" | "turbo" | "cmdline". A par2cmdline is asked its version
    once (``-V``); one that cannot be asked counts as the plain tool, which is
    only given the options every par2cmdline accepts."""
    if is_multipar(par2_exe):
        return "multipar"
    key = str(par2_exe)
    with _FLAVOR_LOCK:
        if key in _FLAVORS:
            return _FLAVORS[key]
    flavor = "cmdline"
    try:
        r = subprocess.run([key, "-V"], capture_output=True, timeout=10, creationflags=_NO_WINDOW)
        if b"turbo" in (r.stdout + r.stderr).lower():
            flavor = "turbo"
    except (OSError, subprocess.SubprocessError):
        pass
    with _FLAVOR_LOCK:
        _FLAVORS[key] = flavor
    return flavor


@dataclass(frozen=True)
class Par2Tuning:
    threads: int            # -t : threads of the recovery computation
    file_threads: int       # -T : files hashed in parallel (verification)
    memory_mb: int          # -m : memory for the recovery computation


_MIB = 1024 * 1024
_RECOVERY_VOLUME = re.compile(r"\.vol\d+[+-]\d+\.par2$", re.IGNORECASE)
_MEMORY_FLOOR_MB = 64
_MEMORY_CEILING_MB = 16 * 1024


def recovery_set_sizes(par2_file) -> Tuple[int, int]:
    """(bytes of recovery volumes, bytes of everything else that is not a
    .par2 file) in the folder of ``par2_file``; zeros when it cannot be read."""
    recovery = data = 0
    try:
        for p in Path(par2_file).parent.iterdir():
            if not p.is_file():
                continue
            if _RECOVERY_VOLUME.search(p.name):
                recovery += p.stat().st_size
            elif p.suffix.lower() != ".par2":
                data += p.stat().st_size
    except OSError:
        pass
    return recovery, data


def tune_par2(par2_file, cpu_count: Optional[int] = None, available_ram: Optional[int] = None,
              threads: int = 0, memory_mb: int = 0,
              sizes: Optional[Tuple[int, int]] = None) -> Par2Tuning:
    """Options for par2cmdline-turbo on this machine and this recovery set.

    * ``-T``: half the logical processors, between 2 and 8. Verification is a
      hashing job limited by the disk: 8 files at once already read the scratch
      SSD array at its full speed.
    * ``-t``: a quarter of the logical processors, at least 4 (never more than
      there are). The recovery computation is limited by memory bandwidth;
      more threads made it slower on the machine this was measured on.
    * ``-m``: the tool rebuilds blocks in passes over the data; the memory
      limit sets how much of each block it handles per pass.
      - data that stays in the Windows cache (well under the free RAM): a sixth
        of the recovery data on disk. A typical repair still takes one pass
        (it needs few blocks); a worst-case one takes about six cheap passes
        with a working set small enough to stay fast.
      - data too large to stay cached: room for all the recovery data, so one
        pass, because every extra pass would read the release from disk again.
      Always between 64 MB and half of the free RAM (16 GB at most).

    ``threads`` / ``memory_mb`` above zero are explicit settings and win.
    ``sizes``: (recovery bytes, data bytes) when already known, else the
    folder of ``par2_file`` is looked at."""
    logical = max(1, int(cpu_count or os.cpu_count() or 4))
    if not threads or threads <= 0:
        threads = min(logical, max(4, logical // 4))
    file_threads = max(2, min(8, logical // 2))
    if memory_mb and memory_mb > 0:
        return Par2Tuning(int(threads), file_threads, int(memory_mb))

    recovery, data = sizes if sizes is not None else recovery_set_sizes(par2_file)
    recovery, data = max(0, int(recovery)), max(0, int(data))
    if available_ram is None:
        try:
            from .ram_spool import available_ram as _free
            available_ram = _free()
        except Exception:
            available_ram = 0
    free = max(0, int(available_ram or 0))
    if free <= 0:
        return Par2Tuning(int(threads), file_threads, _MEMORY_FLOOR_MB)
    ceiling = max(_MEMORY_FLOOR_MB, min(free // 2 // _MIB, _MEMORY_CEILING_MB))
    want = recovery if data > free * 0.6 else recovery // 6
    memory = max(_MEMORY_FLOOR_MB, min(want // _MIB, ceiling))
    return Par2Tuning(int(threads), file_threads, int(memory))


def build_par2_command(par2_exe: str, par2_file: Path, repair: bool, threads: int = 0,
                       tuning: Optional[Par2Tuning] = None, flavor: str = "",
                       scan_extra: bool = False) -> List[str]:
    """Command line for a verify (``repair=False``) or repair run.

    ``scan_extra``: also look at the other files of the folder for data stored
    under another name (obfuscated posts); par2cmdline only does it when the
    files are named, and ``*`` names them all."""
    if is_multipar(par2_exe):
        # /uo: UTF-8 console output (so non-ASCII filenames decode cleanly).
        # par2j uses every core by default; it has no thread-count option.
        return [par2_exe, "r" if repair else "v", "/uo", str(par2_file)]
    flavor = flavor or par2_flavor(par2_exe)
    cmd = [par2_exe, "r" if repair else "v"]
    if tuning is None and threads and threads > 0:
        tuning = Par2Tuning(int(threads), 0, 0)
    if tuning is not None:
        if flavor == "turbo":
            if tuning.threads > 0:
                cmd.append(f"-t{tuning.threads}")
            if tuning.file_threads > 0:
                cmd.append(f"-T{tuning.file_threads}")
        if tuning.memory_mb > 0:
            cmd.append(f"-m{tuning.memory_mb}")
    cmd.append(str(par2_file))
    if scan_extra:
        cmd.append("*")
    return cmd


def _last_lines(output: str, n: int = 2) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    return " / ".join(lines[-n:])[:200]


def classify_par2_result(par2_exe: str, returncode: int, output: str,
                         repair: bool) -> Tuple[bool, bool, str]:
    """Map a finished run to ``(verified_ok, repaired, message)``.

    ``verified_ok`` is True only when the set is known complete on disk — either
    it already was, or this run repaired it. Anything else is a failure; an
    unknown exit code is never read as success.
    """
    if is_multipar(par2_exe):
        # 256 is a FLAG par2j adds to its normal result: "PAR File(s)
        # Incomplete" — a recovery file is damaged (typically one missing
        # article of a .vol*.par2). It says nothing about the data files:
        # 256 = all files complete, 272 = repaired, 268 = still unrepairable.
        note = ""
        if returncode >= _PAR2J_PAR_INCOMPLETE and (returncode & _PAR2J_PAR_INCOMPLETE):
            returncode &= ~_PAR2J_PAR_INCOMPLETE
            note = " (a recovery file is incomplete)"
        if returncode == 0:
            return True, False, "Verified OK" + note
        if returncode == _PAR2J_REPAIRED:
            return True, True, "Repaired" + note
        if returncode > 1 and (returncode & _PAR2J_UNREPAIRABLE):
            return False, False, f"Repair not possible: {_last_lines(output, 1)}"
        if returncode > 1 and (returncode & _PAR2J_INCOMPLETE):
            return False, False, f"Repair needed: {_last_lines(output, 1)}"
        return False, False, f"PAR2 error (exit {returncode}): {_last_lines(output)}"

    # par2cmdline: 0 = set complete (verify) or repaired (repair),
    # 1 = damaged but repairable (verify), 2 = not repairable, >2 = errors.
    if returncode == 0:
        repaired = repair and "repair complete" in output.lower()
        return True, repaired, "Repaired" if repaired else "Verified OK"
    if returncode == 1:
        return False, False, "Repair needed"
    if returncode == 2:
        return False, False, f"Repair not possible: {_last_lines(output, 1)}"
    if returncode == 5:
        return False, False, f"Repair failed: {_last_lines(output, 1)}"
    return False, False, f"PAR2 error (exit {returncode}): {_last_lines(output)}"


@dataclass
class Par2Result:
    """Outcome of one PAR2 run, with what the interface needs to explain it."""
    verified: bool
    repaired: bool
    message: str
    # "ok" | "repaired" | "repairable" (verify only: damage found, enough blocks)
    # | "unrepairable" | "repair_failed" | "error" | "timeout" | "stopped" | "not_started"
    code: str
    blocks_needed: int = 0          # slices to rebuild
    blocks_available: int = 0       # recovery slices found
    blocks_short: int = 0           # how many more would be needed
    files_damaged: int = 0
    files_missing: int = 0
    recovery_incomplete: bool = False   # a .par2 file itself is damaged (par2j flag 256)
    exit_code: int = 0
    seconds: float = 0.0


_FIGURES = (
    ("blocks_needed", re.compile(r"Input File Slice lost\s*:\s*(\d+)")),
    ("blocks_available", re.compile(r"Recovery Slice found\s*:\s*(\d+)")),
    ("blocks_short", re.compile(r"Need (\d+) more slice")),
    ("files_damaged", re.compile(r"Damaged file count\s*:\s*(\d+)")),
    ("files_missing", re.compile(r"Missing file count\s*:\s*(\d+)")),
)
_PERCENT = re.compile(r"^\s*(\d{1,3}(?:\.\d+)?)%")


def parse_par2j_output(output) -> dict:
    """Figures par2j prints (0 for each one it did not print). Never raises:
    a truncated or foreign output simply yields zeros."""
    text = output if isinstance(output, str) else ""
    out = {}
    for name, rx in _FIGURES:
        found = rx.findall(text)
        out[name] = int(found[-1]) if found else 0
    return out


_CMDLINE_FIGURES = (
    ("blocks_used", re.compile(r"(\d+) recovery blocks will be used to repair")),
    ("blocks_have", re.compile(r"You have (\d+) out of (\d+) data blocks available")),
    ("blocks_available", re.compile(r"You have (\d+) recovery blocks available")),
    ("blocks_short", re.compile(r"You need (\d+) more recovery blocks")),
    ("files_damaged", re.compile(r"(\d+) file\(s\) exist but are damaged")),
    ("files_missing", re.compile(r"(\d+) file\(s\) are missing")),
)
_CMDLINE_PERCENT = re.compile(r"^(?:Scanning|Repairing|Verifying):\s*(\d{1,3}(?:\.\d+)?)%")


def parse_par2cmdline_output(output) -> dict:
    """Figures par2cmdline(-turbo) prints, under the same names as
    ``parse_par2j_output`` (0 for what it did not print). Never raises."""
    text = output if isinstance(output, str) else ""
    found = {name: rx.findall(text) for name, rx in _CMDLINE_FIGURES}

    def last(name) -> int:
        return int(found[name][-1]) if found[name] else 0

    if found["blocks_used"]:
        needed = last("blocks_used")
    elif found["blocks_have"]:
        have, total = found["blocks_have"][-1]
        needed = max(0, int(total) - int(have))
    else:
        needed = 0
    return dict(blocks_needed=needed, blocks_available=last("blocks_available"),
                blocks_short=last("blocks_short"), files_damaged=last("files_damaged"),
                files_missing=last("files_missing"))


def _remove_backups(directory: Path, before: set) -> int:
    """par2cmdline keeps the damaged original of each file it repairs as
    ``<name>.1`` (``.2`` ...). After a repair that verified, delete the ones
    THIS run created: nothing reads them and they double the space used."""
    removed = 0
    try:
        for p in directory.iterdir():
            if p.name in before or not p.is_file():
                continue
            m = re.match(r"^(.+)\.(\d+)$", p.name)
            if m and (directory / m.group(1)).is_file():
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    return removed


def _code(par2_exe: str, returncode: int, repair: bool) -> Tuple[str, bool]:
    """(code, recovery_incomplete) from the exit code alone."""
    if not is_multipar(par2_exe):
        if returncode == 0:
            return "ok", False              # "repaired" is decided from the output
        return {1: "repairable", 2: "unrepairable", 5: "repair_failed"}.get(returncode, "error"), False
    incomplete = returncode >= _PAR2J_PAR_INCOMPLETE and bool(returncode & _PAR2J_PAR_INCOMPLETE)
    rc = returncode & ~_PAR2J_PAR_INCOMPLETE if incomplete else returncode
    if rc == 0:
        return "ok", incomplete
    if rc == _PAR2J_REPAIRED:
        return "repaired", incomplete
    if rc > 1 and (rc & _PAR2J_UNREPAIRABLE):
        return "unrepairable", incomplete
    if rc > 1 and (rc & _PAR2J_INCOMPLETE):
        return ("repair_failed" if repair else "repairable"), incomplete
    return "error", incomplete


def run_par2_detailed(par2_exe: str, par2_file: Path, repair: bool = True, threads: int = 0,
                      timeout: float = 3600.0,
                      on_event: Optional[Callable[[str, object], None]] = None,
                      should_stop: Optional[Callable[[], bool]] = None,
                      memory_mb: int = 0) -> Par2Result:
    """Run verify/repair, reading the tool's output as it comes.

    ``threads`` / ``memory_mb``: 0 = tuned for this machine and this set
    (``tune_par2``); they only concern par2cmdline, par2j has no such option.

    ``on_event(kind, value)`` is called from a reader thread with
    ``("phase", "verifying" | "repairing")``, ``("blocks", n)`` (slices to
    rebuild, once known) and ``("percent", 0..100)``. A callback that raises
    is ignored. ``should_stop()`` returning True, or ``timeout`` seconds
    elapsing, kills the tool."""
    par2_file = Path(par2_file)
    multipar = is_multipar(par2_exe)
    before: set = set()
    if multipar:
        cmd = build_par2_command(par2_exe, par2_file, repair, threads)
    else:
        flavor = par2_flavor(par2_exe)
        tuning = tune_par2(par2_file, threads=threads, memory_mb=memory_mb)
        try:                                     # misnamed files (obfuscated posts) are only looked for when told
            scan_extra = not par2_listed_files_present(par2_file)[0]
        except Exception:
            scan_extra = True
        cmd = build_par2_command(par2_exe, par2_file, repair, tuning=tuning, flavor=flavor, scan_extra=scan_extra)
        try:
            before = {p.name for p in par2_file.parent.iterdir()}
        except OSError:
            before = set()
    logger.info("Running PAR2: %s", " ".join(cmd))
    start = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                cwd=str(Path(par2_file).parent), creationflags=_NO_WINDOW)
    except OSError as e:
        return Par2Result(False, False, f"PAR2 could not be started: {e}", "not_started")
    try:
        from .child_procs import adopt
        adopt(proc)                      # ends with the program, and with its Stop button
    except Exception:
        pass

    chunks: List[str] = []

    def emit(kind, value):
        if on_event is not None:
            try:
                on_event(kind, value)
            except Exception:
                pass

    def handle_cmdline(line: str) -> None:
        if line.startswith("Verifying source files"):
            emit("phase", "verifying")
        elif line.startswith("Computing Reed Solomon"):
            emit("phase", "repairing")
        elif "recovery blocks will be used to repair" in line:
            n = parse_par2cmdline_output(line)["blocks_needed"]
            if n:
                emit("blocks", n)
        else:
            m = _CMDLINE_PERCENT.match(line)
            if m:
                emit("percent", min(100.0, float(m.group(1))))

    def handle(line: str) -> None:
        if not multipar:
            handle_cmdline(line.strip())
            return
        if line.startswith("Verifying Input File"):
            emit("phase", "verifying")
        elif line.startswith("Repairing file"):
            emit("phase", "repairing")
        elif line.startswith("Input File Slice lost"):
            n = parse_par2j_output(line)["blocks_needed"]
            if n:
                emit("blocks", n)
        else:
            m = _PERCENT.match(line)
            if m:
                emit("percent", min(100.0, float(m.group(1))))

    def read() -> None:
        pending = ""
        try:
            while True:
                data = proc.stdout.read1(4096)
                if not data:
                    break
                text = data.decode("utf-8", "replace")
                chunks.append(text)
                pending += text
                parts = re.split(r"[\r\n]", pending)
                pending = parts.pop()
                for line in parts:
                    if line:
                        handle(line)
            if pending:
                handle(pending)
        except Exception:
            pass

    reader = threading.Thread(target=read, name="par2-output", daemon=True)
    reader.start()
    ended = ""
    while True:
        try:
            proc.wait(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            if should_stop is not None and should_stop():
                ended = "stopped"
            elif time.time() - start > timeout:
                ended = "timeout"
            if ended:
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait()
                break
    reader.join(timeout=5)
    try:
        proc.stdout.close()
    except Exception:
        pass
    elapsed = time.time() - start
    output = "".join(chunks)
    if ended:
        message = "Stopped" if ended == "stopped" else "PAR2 timed out"
        logger.warning("PAR2 %s after %.1fs", ended, elapsed)
        return Par2Result(False, False, message, ended, exit_code=proc.returncode or 0, seconds=elapsed)

    verified, repaired, message = classify_par2_result(par2_exe, proc.returncode, output, repair)
    code, incomplete = _code(par2_exe, proc.returncode, repair)
    if code == "ok" and repaired:
        code = "repaired"
    fig = parse_par2j_output(output) if multipar else parse_par2cmdline_output(output)
    if not multipar and verified and repaired and before:
        gone = _remove_backups(par2_file.parent, before)
        if gone:
            logger.info("PAR2: %d backup file(s) of the repair removed", gone)
    if code == "unrepairable" and not fig["blocks_short"]:
        fig["blocks_short"] = max(0, fig["blocks_needed"] - fig["blocks_available"])
    if verified:
        logger.info("PAR2 %s (%.1fs)", "repair completed" if repaired else "verification OK", elapsed)
    else:
        logger.warning("PAR2 exit %d after %.1fs: %s", proc.returncode, elapsed, message)
    return Par2Result(verified, repaired, message, code, recovery_incomplete=incomplete,
                      exit_code=proc.returncode, seconds=elapsed, **fig)


def run_par2(par2_exe: str, par2_file: Path, repair: bool = True, threads: int = 0,
             timeout: float = 3600.0, memory_mb: int = 0) -> Tuple[bool, bool, str]:
    """Run verify/repair on ``par2_file``; returns ``(verified_ok, repaired, message)``."""
    r = run_par2_detailed(par2_exe, par2_file, repair=repair, threads=threads, timeout=timeout,
                          memory_mb=memory_mb)
    if r.code in ("not_started", "timeout"):
        return False, False, r.message
    return r.verified, r.repaired, f"{r.message} ({r.seconds:.1f}s)"


def par2_listed_files_present(par2_file: Path, directory: Optional[Path] = None) -> Tuple[bool, str]:
    """Cheap completeness check: is every file the recovery set protects present
    in ``directory`` under its real name and with its exact size?

    This does NOT hash anything. It is the second half of the "quick check" used
    when the download itself already proved every article intact (per-article
    yEnc CRC32): if the names and sizes also match the PAR2 file list, there is
    nothing for PAR2 to repair or rename, so the full verify pass can be skipped.
    """
    from .par2_database import Par2FileDatabase

    par2_file = Path(par2_file)
    directory = Path(directory) if directory else par2_file.parent
    try:
        meta = Par2FileDatabase().parse_par2_file(par2_file)
    except Exception as e:
        return False, f"cannot read {par2_file.name}: {e}"
    if not meta.files:
        return False, f"{par2_file.name} lists no files"
    for entry in meta.files.values():
        name = entry.filename.replace("\\", "/").rsplit("/", 1)[-1]
        size = None
        # The download engine stores a file under a sanitised name (every
        # character outside [alnum . - _] becomes '_'): accept either spelling.
        for candidate in (name, engine_safe_name(name)):
            try:
                size = os.path.getsize(directory / candidate)
                break
            except OSError:
                continue
        if size is None:
            return False, f"missing: {name}"
        if size != entry.size:
            return False, f"size mismatch: {name} ({size} != {entry.size})"
    return True, f"{len(meta.files)} file(s) present with expected sizes"


def engine_safe_name(name: str) -> str:
    """The on-disk name TurboEngineV2._prepare_file gives a file called ``name``."""
    return "".join(c if c.isalnum() or c in ".-_" else "_" for c in name)
