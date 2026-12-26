"""
DLER Configuration System
==========================

Persistent configuration with:
- JSON storage
- Environment variable overrides
- Windows user-scoped DPAPI for credentials
- Validation
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Optional
import logging
import tempfile
import threading

from .credentials import CredentialError, protect, unprotect
from src.core.ingest_api import valid_token

from src import __version__

logger = logging.getLogger(__name__)

CONFIG_DIR = Path.home() / ".dler"
CONFIG_FILE = CONFIG_DIR / "config.json"


def _only_known(dc_type, data) -> dict:
    """Filtre `data` aux seuls champs de `dc_type` — tolère les clés inconnues
    (config d'une autre version, fichier édité à la main) au lieu de planter.
    Sans ça, une seule clé inattendue ferait lever from_dict, et load_config
    retomberait EN SILENCE sur les défauts (= TOUS les réglages effacés)."""
    valid = {f.name for f in fields(dc_type)}
    return {k: v for k, v in (data or {}).items() if k in valid}


@dataclass
class ServerConfig:
    """NNTP server configuration."""
    host: str = ""
    port: int = 563
    username: str = field(default="", repr=False)
    password: str = field(default="", repr=False)
    use_ssl: bool = True
    connections: int = 20
    timeout: int = 30


@dataclass
class DownloadConfig:
    """Download settings."""
    work_dir: str = field(
        default_factory=lambda: str(Path.home() / "Downloads" / "dler")
    )
    temp_dir: str = field(
        default_factory=lambda: str(Path.home() / ".dler" / "temp")
    )
    max_retries: int = 3
    segment_timeout: int = 60
    verify_crc: bool = True
    auto_extract: bool = True
    auto_repair: bool = True
    delete_after_extract: bool = False

    # Only work_dir is serialized. Older Python callers may still use output_dir.
    @property
    def output_dir(self) -> str:
        return self.work_dir

    @output_dir.setter
    def output_dir(self, value: str) -> None:
        self.work_dir = value


@dataclass
class CacheSettings:
    """Cache configuration."""
    enabled: bool = True
    max_size_gb: float = 10.0
    segment_ttl_hours: int = 24
    memory_cache_mb: int = 512


@dataclass
class UIConfig:
    """UI settings."""
    dark_mode: bool = True
    # "" = déduit de dark_mode (anciens fichiers) ; sinon "auto" | "light" | "dark"
    theme: str = ""
    # "auto" (langue de Windows) | "fr" | "en"
    language: str = "auto"
    refresh_rate_ms: int = 500
    show_speed_graph: bool = True
    show_connections: bool = True
    compact_mode: bool = False
    show_completion_summary: bool = False  # Show completion popup after download
    # System tray settings
    minimize_to_tray: bool = False       # Minimize to tray instead of closing
    start_minimized: bool = False       # Start minimized in system tray
    start_with_windows: bool = False    # Auto-start with Windows


@dataclass
class TurboConfig:
    """Turbo V2 engine settings."""
    decoder_threads: int = 0  # 0 = auto (CPU count)
    writer_threads: int = 8
    pipeline_depth: int = 48   # in-flight BODY requests per connection (deep = fills the BDP on a fat link)
    write_through: bool = True  # direct write compatibility
    # Queue sizes for buffering (larger = more RAM but smoother download)
    raw_queue_size: int = 16000    # ~12 GB buffer (16000 × 750KB)
    write_queue_size: int = 8000   # ~6 GB buffer (8000 × 750KB)
    min_connections: int = 100            # dynamic pool floor
    max_pipeline_depth: int = 200       # AIMD ceiling
    use_adaptive_pipeline: bool = True  # throughput-AIMD depth
    use_multiprocess: bool = False       # shard files across processes (disk mode; escapes the GIL)
    num_processes: int = 0              # 0 = auto (cpu_count)
    # RAM -> SSD cooperation: scratch files are assembled in RAM and written
    # once, in order, in large unbuffered requests (see core/ram_spool.py).
    # False = legacy write path (write_through / mmap above).
    ram_spool: bool = True
    ram_buffer_gb: float = 0.0          # RAM the spool may hold; 0 = auto (1/4 of free RAM, max 32 GB)

    def engine_kwargs(self) -> dict:
        """One performance policy for local execution and the MP coordinator."""
        return dict(decoder_threads=self.decoder_threads or 0,
                    writer_threads=self.writer_threads or 8,
                    pipeline_depth=self.pipeline_depth or 20,
                    write_through=self.write_through,
                    raw_queue_size=self.raw_queue_size,
                    write_queue_size=self.write_queue_size,
                    use_adaptive_pipeline=self.use_adaptive_pipeline,
                    min_connections=self.min_connections,
                    max_pipeline_depth=self.max_pipeline_depth)

    def spool_kwargs(self) -> dict:
        """The engine keyword arguments for the RAM spool."""
        try:
            mb = int(float(self.ram_buffer_gb) * 1024)
        except (TypeError, ValueError):
            mb = 0
        return {"ram_spool": bool(self.ram_spool), "ram_buffer_mb": max(0, mb)}


@dataclass
class PostProcessConfig:
    """Post-processing settings (PAR2 verification + extraction)."""
    enabled: bool = True
    extract_dir: str = field(
        default_factory=lambda: str(Path.home() / "Downloads" / "dler_extracted")
    )
    par2_verify: bool = True
    par2_repair: bool = True
    auto_extract: bool = True
    cleanup_after_extract: bool = True
    par2_path: str = ""  # Empty = auto-detect (bundled par2cmdline-turbo, then MultiPar)
    par2_threads: int = 0      # par2cmdline-turbo -t ; 0 = tuned for the machine
    par2_memory_mb: int = 0    # par2cmdline-turbo -m ; 0 = tuned for the release and the free RAM
    sevenzip_path: str = ""  # Empty = auto-detect
    # Optimization settings
    parallel_extraction: bool = True       # Extract multiple archives in parallel
    max_parallel_extractions: int = 3      # Max concurrent 7z processes
    streaming_par2: bool = True            # Start PAR2 during download
    parallel_move_threads: int = 8         # Threads for batch file move


@dataclass
class WatchFolderConfig:
    """Auto-ingest *.nzb files dropped into a watched folder."""
    enabled: bool = False
    folder: str = ""                 # empty = unset
    poll_interval_s: int = 5         # surveillance timer: seconds between scans (1-3600)
    auto_start: bool = True          # start download immediately vs queue only


@dataclass
class PostScriptConfig:
    """Run a user command after each download (automation hook)."""
    enabled: bool = False
    command: str = ""                # full command line, run via shell
    timeout_s: int = 300


@dataclass
class IngestApiConfig:
    """Local HTTP endpoint for submitting NZB files."""
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = field(default="", repr=False)


@dataclass
class Config:
    """Main configuration container."""
    server: ServerConfig = field(default_factory=ServerConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    cache: CacheSettings = field(default_factory=CacheSettings)
    ui: UIConfig = field(default_factory=UIConfig)
    turbo: TurboConfig = field(default_factory=TurboConfig)
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)
    watchfolder: WatchFolderConfig = field(default_factory=WatchFolderConfig)
    post_script: PostScriptConfig = field(default_factory=PostScriptConfig)
    ingest_api: IngestApiConfig = field(default_factory=IngestApiConfig)
    version: str = __version__

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        """Create from dictionary."""
        download = dict(data.get("download") or {})
        if "work_dir" not in download and "output_dir" in download:
            download["work_dir"] = download["output_dir"]
        return cls(
            server=ServerConfig(**_only_known(ServerConfig, data.get("server"))),
            download=DownloadConfig(**_only_known(DownloadConfig, download)),
            cache=CacheSettings(**_only_known(CacheSettings, data.get("cache"))),
            ui=UIConfig(**_only_known(UIConfig, data.get("ui"))),
            turbo=TurboConfig(**_only_known(TurboConfig, data.get("turbo"))),
            postprocess=PostProcessConfig(**_only_known(PostProcessConfig, data.get("postprocess"))),
            watchfolder=WatchFolderConfig(**_only_known(WatchFolderConfig, data.get("watchfolder"))),
            post_script=PostScriptConfig(**_only_known(PostScriptConfig, data.get("post_script"))),
            ingest_api=IngestApiConfig(**_only_known(IngestApiConfig, data.get("ingest_api"))),
            version=__version__,
        )

    def validate(self) -> list[str]:
        """Validate configuration. Returns list of errors."""
        errors = []

        if self.server.port < 1 or self.server.port > 65535:
            errors.append("Invalid port number")

        if self.server.connections < 1 or self.server.connections > 200:
            errors.append("Connections must be between 1 and 200")

        if self.cache.max_size_gb < 0.1:
            errors.append("Cache size must be at least 0.1 GB")

        if self.download.max_retries < 0:
            errors.append("Max retries must be at least 0")

        # Turbo V2 validation
        if self.turbo.writer_threads < 1 or self.turbo.writer_threads > 32:
            errors.append("Writer threads must be between 1 and 32")

        if self.turbo.pipeline_depth < 1 or self.turbo.pipeline_depth > 200:
            errors.append("Pipeline depth must be between 1 and 200")

        if self.turbo.max_pipeline_depth < self.turbo.pipeline_depth or self.turbo.max_pipeline_depth > 200:
            errors.append("Max pipeline depth must be >= pipeline_depth and <= 200")
        if self.turbo.min_connections < 1:
            errors.append("Min connections must be at least 1")

        # Post-process optimization validation
        if self.postprocess.max_parallel_extractions < 1 or self.postprocess.max_parallel_extractions > 8:
            errors.append("Max parallel extractions must be between 1 and 8")

        if self.postprocess.parallel_move_threads < 1 or self.postprocess.parallel_move_threads > 32:
            errors.append("Parallel move threads must be between 1 and 32")

        # Automation validation
        if self.watchfolder.poll_interval_s < 1 or self.watchfolder.poll_interval_s > 3600:
            errors.append("Watchfolder surveillance timer must be between 1 and 3600 seconds")
        if self.watchfolder.enabled:
            from pathlib import Path as _P
            if not self.watchfolder.folder or not _P(self.watchfolder.folder).is_dir():
                errors.append("Watchfolder is enabled but its folder is unset or missing")
        if self.post_script.timeout_s < 1:
            errors.append("Post-script timeout must be at least 1 second")

        if self.ingest_api.port < 1 or self.ingest_api.port > 65535:
            errors.append("Ingest API port must be between 1 and 65535")

        if self.ingest_api.enabled and not valid_token(self.ingest_api.token):
            errors.append("Ingest API token required")
        if self.ingest_api.host != "127.0.0.1":
            errors.append("Only local connections are supported")
        from src.core.workspace import check_layout
        try:
            check_layout(self)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            errors.append(f"Invalid working folder: {exc}")
        return errors


_LOCK = threading.RLock()
_SECRETS = (("server", "username"), ("server", "password"), ("ingest_api", "token"))
_FORMAT = "dpapi-user-v1"
_ENV = {
    "DLER_HOST": ("server", "host", str),
    "DLER_PORT": ("server", "port", int),
    "DLER_USER": ("server", "username", str),
    "DLER_PASS": ("server", "password", str),
    "DLER_CONNECTIONS": ("server", "connections", int),
    "DLER_OUTPUT": ("download", "work_dir", str),
    "DLER_CACHE_SIZE": ("cache", "max_size_gb", float),
}


def _encode(config: Config) -> bytes:
    data = config.to_dict()
    # A running override must never become a permanent setting on autosave.
    for (section, name), original in getattr(config, "_overrides", {}).items():
        data[section][name] = original
    for section, name in _SECRETS:
        data[section][name] = protect(data[section][name])
    data["credential_store"] = _FORMAT
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _read_file(path: Path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not data:
        raise ValueError("Invalid configuration object")
    for key in ("server", "download", "cache", "ui", "turbo", "postprocess",
                "watchfolder", "post_script", "ingest_api"):
        if key in data and not isinstance(data[key], dict):
            raise ValueError("Invalid configuration section")
    store = data.get("credential_store")
    if store is not None and store != _FORMAT:
        raise CredentialError("Unsupported credential format. Configuration left unchanged.")
    migrate = "output_dir" in data.get("download", {})
    for section, name in _SECRETS:
        value = data.get(section, {}).get(name, "")
        if not isinstance(value, str):
            raise ValueError("Invalid credential type")
        if value:
            if store == _FORMAT:
                data[section][name] = unprotect(value)
            else:
                migrate = True
    cfg = Config.from_dict(data)
    if cfg.ingest_api.enabled and not valid_token(cfg.ingest_api.token):
        cfg.ingest_api.enabled = False
        logger.warning("Ingest API disabled. Set a non-empty access token to enable it.")
        migrate = True
    if cfg.ingest_api.host != "127.0.0.1":
        cfg.ingest_api.host = "127.0.0.1"
        migrate = True
    return cfg, migrate


def _atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _backup() -> Path:
    return CONFIG_FILE.with_name(CONFIG_FILE.name + ".bak")


def _load_persistent() -> Config:
    broken = False
    for path in (CONFIG_FILE, _backup()):
        try:
            config, migrate = _read_file(path)
        except FileNotFoundError:
            continue
        except (ValueError, TypeError):
            logger.warning("Malformed configuration file %s", path.name)
            broken = True
            continue
        # An inaccessible file or unavailable Windows key is never treated as a fresh profile.
        if path != CONFIG_FILE or migrate:
            protected = _encode(config)
            _atomic(_backup(), protected)
            _atomic(CONFIG_FILE, protected)
            logger.info("Configuration %s", "recovered" if path != CONFIG_FILE else "migrated")
        return config
    if broken:
        raise ValueError("Configuration and backup unavailable. Existing files were left untouched.")
    config = Config()
    config.ui.theme = "auto"
    return config


def load_config() -> Config:
    with _LOCK:
        config = _load_persistent()
    config._overrides = {}
    for env, (section, name, convert) in _ENV.items():
        value = os.environ.get(env)
        if value:
            try:
                effective = convert(value)
            except ValueError:
                logger.warning("Invalid override for %s", env)
                continue
            obj = getattr(config, section)
            config._overrides[section, name] = getattr(obj, name)
            setattr(obj, name, effective)
    return config


def save_config(config: Config) -> bool:
    """Replace the current file only after protecting all secrets and backing up valid settings."""
    try:
        with _LOCK:
            current = _encode(config)
            previous = current
            if CONFIG_FILE.exists():
                try:
                    valid, _ = _read_file(CONFIG_FILE)
                    previous = _encode(valid)
                except (ValueError, TypeError):
                    # Never rotate invalid data into the backup.
                    valid, _ = _read_file(_backup())
                    previous = _encode(valid)
            _atomic(_backup(), previous)
            _atomic(CONFIG_FILE, current)
        return True
    except Exception as exc:
        logger.error("Configuration not saved (%s)", type(exc).__name__)
        return False


def get_default_config() -> Config:
    return Config()


def ensure_directories(config: Config) -> None:
    # Validate and initialize download paths only when starting a job.
    for child in ("cache", "logs"):
        (CONFIG_DIR / child).mkdir(parents=True, exist_ok=True)
