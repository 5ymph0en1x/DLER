<div align="center">
    <img src="assets/matrix-banner.svg" alt="DLER Matrix Banner" width="100%">
</div>

# DLER v3.0.0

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

> [!IMPORTANT]
> DLER clears leftover files in its working folder at startup and before a download. Keep your NZBs, completed files and personal documents elsewhere.

Settings are stored in `%USERPROFILE%\.dler\config.json` and logs in `%USERPROFILE%\.dler\logs`. Keep your configuration private. It can contain your server password and API token.

## Reading the progress display

**Receive** tracks articles arriving from your provider. **Verify** reports integrity checks and any PAR2 work. **Extract** or **Move** shows how much has reached its final location. The throughput chart separates incoming data from data written to the destination.

For eligible RAR and split 7z sets, DLER starts extracting while later volumes are still downloading. Other releases can move to the destination as files become ready. If a required volume is damaged, DLER stops early extraction, keeps the input files for repair and retries extraction after a successful repair. Check the history and log for details if recovery is impossible.

## What's new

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
- **Threads and queues** — Positive limits are shared across workers. Automatic decoding uses up to 24 logical CPUs in worker mode. An explicit queue size of zero removes that queue's limit.
- **Connections** — The minimum is bounded by the active worker count and the provider cap. Pipeline depths apply to each connection.
- **Memory** — The RAM spool assembles temporary files before writing them to disk. A zero budget automatically targets a quarter of free memory, bounded between 256 MiB and 32 GiB. This budget covers the spool only.

Look for `[MP] effective budgets` in `%USERPROFILE%\.dler\logs\dler.log` to check how settings were divided. `[FLOW]` entries help distinguish connection startup, article transfer and pending disk writes.

## Automation

- **Watch folder** — DLER waits for incoming NZBs to stabilize, queues them and moves the NZBs into `_processed`. Use a folder separate from the working directory.
- **Local HTTP API** — Disabled by default. Enable `ingest_api` for `127.0.0.1:8765`. `GET /health` checks availability. `POST /enqueue` accepts the raw NZB body up to 64 MiB with optional `X-Release-Name` and `X-Dedup-Key` headers. Configure a token and send `Authorization: Bearer <token>` when submitting files.
- **Post-download command** — A trusted local command can read the `DLER_*` environment variables documented in [post_script.py](src/core/post_script.py). For Telegram, see [Optional notifications](#optional-notifications).

### Optional notifications

Use [dler_telegram.ps1](dler_telegram.ps1) as the post-download command if you want to send status cards. The script reads `DLER_TG_TOKEN` and `DLER_TG_CHAT_ID` from the local environment. Keep both values private. By default the card omits the download name and destination path. Set `DLER_TG_SHOW_NAME=1` to include the name.

To preview a card locally without sending a message, run in PowerShell with Microsoft Edge installed

```powershell
$env:DLER_TG_DRYRUN = '1'
.\dler_telegram.ps1
```

## Build and run

The Windows x64 build uses **free-threaded CPython 3.14t** and a single AVX2 decoder. From the repository root, run `.\build.bat` to create `dist\DLER.exe`. See [BUILD.md](BUILD.md) for the prerequisites, how to run from source and how to rebuild the decoder.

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
