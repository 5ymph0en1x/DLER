<div align="center">
    <img src="assets/matrix-banner.svg" alt="DLER Matrix Banner" width="100%">
</div>

# DLER v3.0.2

DLER is a Windows desktop app that downloads Usenet files from NZBs. Drop an NZB into the window to start. DLER checks the incoming articles, repairs damaged files when recovery data is available, and extracts archives to your destination.

[Build this revision](BUILD.md) · [What's new](#whats-new) · [Performance settings](#performance-settings)

<div align="center">
    <img src="screenshots/dler.png" width="760" alt="DLER in dark mode, receiving articles and extracting files at the same time. The chart compares network and destination throughput.">
    <br>
    <em>English interface with demonstration data. Both English and French support light, dark and automatic themes.</em>
</div>

## Quick start

1. Use Windows x64 and a processor with AVX2. Run **`DLER.exe`** from the project’s GitHub Releases page or [build it locally](BUILD.md). Python and the archive tools are included in the executable.
2. Open **Settings** and enter your provider's NNTP host, credentials and connection limit. The defaults are TLS on port `563` and 20 connections. Use your provider's settings if they differ.
3. Choose a **dedicated working folder** and a separate destination for completed files. A fast SSD is useful for the working folder.
4. Drag one or more `.nzb` files into the window or choose **Add an NZB**. DLER processes the queue in order.

## Upgrading from an earlier version

Close older copies of DLER before starting v3.0.2. Versions before 3.0.1 can still empty the working folder. The first launch migrates `download.output_dir` to `download.work_dir` without moving or deleting existing downloads. Use an absolute path on a drive that supports Windows file locking and stable directory identifiers. Avoid junctions and symbolic links in that path.

- **With post-processing on**, completed files go to the configured destination. If you keep the original archives, look for them under `Completed` in the working folder.
- **With post-processing off**, each finished NZB gets its own folder under `<work_dir>\Completed`. A repeated name gets a suffix so the previous files stay intact.
- **Temporary files** live in `<work_dir>\.dler-workspace`. DLER creates this folder and its `.dler-work` marker. It refuses to adopt an existing unmarked folder. If that happens, choose another working folder. There is no startup purge. After an interruption, check the per-job `data` folders for unfinished files. DLER can reclaim marked failed downloads under `_echecs` when space runs low.

DLER stores settings in `%USERPROFILE%\.dler\config.json`, keeps the previous valid settings in `config.json.bak` and writes logs under `%USERPROFILE%\.dler\logs`. `dler.log` rotates at 5 MiB and DLER keeps the three previous files. If the main JSON file is damaged, DLER tries the backup. If neither copy can be read, keep both files for recovery.

Windows DPAPI protects the NNTP username, password and local API token in both files. Use the same Windows account when upgrading. Enter credentials through Settings. Keep the files private, as other settings and paths remain readable. Environment overrides such as `DLER_PASS` and `DLER_OUTPUT` apply to the current process only.

## Reading the progress display

**Receive** tracks articles arriving from your provider. **Verify** reports integrity checks and any PAR2 work. **Extract** or **Move** shows how much has reached its final location. The throughput chart separates incoming data from data written to the destination.

For eligible RAR and split 7z sets, DLER starts extracting while later volumes are still downloading. Other releases can move to the destination as files become ready. If a required volume is damaged, DLER stops early extraction, keeps the input files for repair and retries extraction after a successful repair. Check the history and log for details if recovery is impossible.

## What's new

### v3.0.2

| Change | Effect |
| --- | --- |
| Article queues | The queues between the network, the decoder and the writers are limited to a quarter of free memory, measured at the start of each download. The configured sizes are upper limits. |
| AVX2 check | The decoder carries the name of its instruction set. DLER does not load it when the processor or Windows lacks AVX2 and stops at start-up with the reason. |
| Log file | `dler.log` rotates at 5 MiB and keeps three previous files. |
| Executable size | NumPy and Pillow's AVIF codec are no longer bundled and the logo is 512 pixels wide. The executable shrinks from 39 MB to 20 MB. |
| Dependencies | `diskcache`, `numpy` and `pycryptodomex` are no longer installed. |
| Removed code | The unused batch decoding entry point, `UnbufferedWriter`, the old speed graph widget and the cache settings are removed. An old `cache` section in `config.json` is ignored. |

### v3.0.1

| Change | Effect |
| --- | --- |
| Working folder | Each job uses a private, marked directory. Cleanup checks ownership and holds an exclusive lock. |
| Raw downloads | Disabling post-processing keeps completed downloads across jobs and restarts. |
| Single instance | A second launch asks the existing window for the same Windows profile to come forward. |
| Settings recovery | Saves use an atomic replacement and a separate backup. |
| Credentials | Windows protects the server credentials and API token during migration and subsequent saves. |
| Local API | Submitting an NZB requires a token. DLER checks the host, origin and request body and limits socket wait time. |
| yEnc decoding | The AVX2 decoder remains the default. NumPy provides the fallback without a JIT dependency. |
| Windows build | Every build recompiles the decoder. Packaging stops if the native sources or binary have changed since compilation. |

### v3.0.0

DLER uses **free-threaded CPython 3.14t** and the native AVX2 yEnc decoder. The default engine runs in a single process. Optional worker processes now receive their share of the configured connection, thread, queue and memory budgets. The window reports the effective totals.

| Change | Effect |
| --- | --- |
| Early failure detection | A confirmed missing article, CRC failure or write error stops extraction of a damaged volume. A missing recovery file alone leaves intact data usable. |
| RAR volume order | DLER schedules volumes in archive order even when their entries are shuffled in the NZB. |
| Split 7z archives | Measuring the final two parts separately lets extraction start early when the penultimate part is short. |
| Connection startup | The first ready connection can request articles while the others connect. Pending connections count against the provider limit. |
| Disk writes | Destination writes shrink under memory pressure and grow after reception ends. Logs separate network time from the time spent finishing writes. |
| NZB parsing | The main process shares one incremental XML scan across classification, size calculation and scheduling. |
| Worker notifications | Workers send new volume events without repeatedly sending the complete list of finished files. |

In a local test with **88 files and 26,197 segments**, median NZB preparation time fell from **267.2 ms to 60.6 ms** over seven warmed runs per path. Peak Python allocations measured separately with `tracemalloc` fell from **7.06 MiB to 1.18 MiB**. These measurements cover preparation only. End-to-end performance also depends on the provider, network, CPU and disks.

### Earlier releases

- **2.0.0** introduced worker processes, watch folders, post-download commands, Telegram notifications and cancellation throughout the pipeline.
- **1.3.0** added IPv4 and IPv6 support, adaptive pipelining and TLS session resumption.
- **1.2.x and earlier** added multi-volume RAR handling, incremental verification and sequential NZB queues.

## Performance settings

Start with the defaults and your provider's actual connection limit. If **Receive** finishes well before **Extract** or **Move**, check destination throughput and free space before raising the connection count.

For advanced tuning, close DLER and edit the existing `turbo` section of `config.json`. The following example enables two workers. Merge the values with your existing settings and keep the rest of the file.

```json
{
  "turbo": {
    "use_multiprocess": true,
    "num_processes": 2,
    "decoder_threads": 0,
    "writer_threads": 8,
    "raw_queue_size": 16000,
    "write_queue_size": 8000,
    "min_connections": 10,
    "pipeline_depth": 48,
    "max_pipeline_depth": 200,
    "use_adaptive_pipeline": true,
    "ram_spool": true,
    "ram_buffer_gb": 0
  }
}
```

- **Processes** — `use_multiprocess` defaults to `false`. With workers enabled, `num_processes: 0` selects one worker in DLER. File count and available resources can lower a manual request.
- **Threads and queues** — Positive limits are shared across workers. Automatic decoding uses up to 24 logical CPUs in worker mode. Queue sizes are upper limits. DLER lowers both when together they could hold more than a quarter of free memory, and the log then shows a `[QUEUES]` entry. An explicit queue size of zero removes that queue's limit.
- **Connections** — The minimum is bounded by the active worker count and the provider cap. Pipeline depths apply to each connection.
- **Memory** — The RAM spool assembles temporary files before writing them to disk. A zero budget automatically targets a quarter of free memory, bounded between 256 MiB and 32 GiB. This budget covers the spool only. The article queues have their own limit.

Look for `[MP] effective budgets` in `%USERPROFILE%\.dler\logs\dler.log` to check how settings were divided. `[FLOW]` entries help distinguish connection startup, article transfer and pending disk writes.

## Automation

- **Watch folder** — DLER waits for incoming NZBs to stabilize, queues them and moves the NZBs into `_processed`. Use a folder separate from the working directory.
- **Local HTTP API** — Disabled by default. In Settings, choose a long random token of 1–512 printable ASCII characters without spaces, then enable the API. DLER disables older configurations that enabled the API without a valid token.
- **Post-download command** — A trusted local command can read the `DLER_*` environment variables documented in [post_script.py](src/core/post_script.py). For Telegram, see [Optional notifications](#optional-notifications).

### Submitting NZBs locally

The API listens only on `127.0.0.1`, by default on port `8765`. Use `127.0.0.1` or `localhost` with the configured port in the `Host` header. If present, `Origin` must match the local HTTP address. The socket timeout is 10 seconds.

- `GET /health` returns status and version without credentials.
- `POST /enqueue` requires `Authorization: Bearer <token>` and a raw NZB XML body of up to 64 MiB. Send `Content-Type: application/x-nzb` and a known `Content-Length`. The optional `X-Release-Name` and `X-Dedup-Key` headers set the display name and prevent duplicate submissions.

### Optional notifications

Use [dler_telegram.ps1](dler_telegram.ps1) as the post-download command if you want to send status cards. The script reads `DLER_TG_TOKEN` and `DLER_TG_CHAT_ID` from the local environment. Keep both values private. By default the card omits the download name and destination path. Set `DLER_TG_SHOW_NAME=1` to include the name.

To preview a card locally without sending a message, run in PowerShell with Microsoft Edge installed

```powershell
$env:DLER_TG_DRYRUN = '1'
.\dler_telegram.ps1
```

## Build and run

The Windows x64 build uses **free-threaded CPython 3.14t** and a single AVX2 decoder. Install the Visual Studio x64 C++ build tools and Windows SDK. From the repository root, run `.\build.bat` to create `dist\DLER.exe`. See [BUILD.md](BUILD.md) for the prerequisites, how to run from source and how to rebuild the decoder.

## License and credits

DLER is distributed under the [MIT License](LICENSE). The bundled third-party tools retain their own licenses.

- yEnc specification by Jeremy Nixon
- 7-Zip by Igor Pavlov
- UnRAR by Alexander Roshal and RARLAB
- par2cmdline-turbo for PAR2 verification and repair
- MultiPar by Yutaka Sawada as the PAR2 fallback

<div align="center">
    <img src="logo.png" width="200" alt="DLER">
</div>
