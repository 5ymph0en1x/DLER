# DLER - optional Telegram completion card
# Set DLER_TG_TOKEN and DLER_TG_CHAT_ID outside the repository.
# DLER_TG_DRYRUN=1 renders a local preview. DLER_TG_SHOW_NAME=1 opts in to names.
$ErrorActionPreference = 'Stop'
$preview = $env:DLER_TG_DRYRUN -eq '1'
$Token = $env:DLER_TG_TOKEN
$ChatId = $env:DLER_TG_CHAT_ID
if (-not $preview -and ([string]::IsNullOrWhiteSpace($Token) -or [string]::IsNullOrWhiteSpace($ChatId))) {
    throw 'Set DLER_TG_TOKEN and DLER_TG_CHAT_ID in the local environment.'
}
# Avoid passing Telegram credentials to the renderer.
$env:DLER_TG_TOKEN = $null
$env:DLER_TG_CHAT_ID = $null

# --- Contexte fourni par DLER ---
$rel   = if ($env:DLER_TG_SHOW_NAME -eq '1' -and $env:DLER_RELEASE) { $env:DLER_RELEASE } else { 'Téléchargement DLER' }
$ok    = ($env:DLER_SUCCESS  -eq '1')
$rep   = ($env:DLER_REPAIRED -eq '1')
$files = 0;  [void][int]::TryParse($env:DLER_FILES_EXTRACTED, [ref]$files)
$bytes = 0L; [void][int64]::TryParse($env:DLER_DOWNLOAD_BYTES, [ref]$bytes)
$dur   = 0;  [void][int]::TryParse($env:DLER_DURATION_S, [ref]$dur)
$segD  = 0;  [void][int]::TryParse($env:DLER_SEGMENTS_DONE, [ref]$segD)
$segT  = 0;  [void][int]::TryParse($env:DLER_SEGMENTS_TOTAL, [ref]$segT)
$conns = 0;  [void][int]::TryParse($env:DLER_CONNECTIONS, [ref]$conns)
$procs = 1;  [void][int]::TryParse($env:DLER_NUM_PROCESSES, [ref]$procs)
$mbps  = 0.0; [void][double]::TryParse(($env:DLER_AVG_SPEED_MBPS -replace ',', '.'),
                 [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$mbps)
$dlM   = 0.0; [void][double]::TryParse(($env:DLER_DL_MBPS -replace ',', '.'), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$dlM)
$dlS   = 0.0; [void][double]::TryParse(($env:DLER_DL_S -replace ',', '.'), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$dlS)
$fM    = 0.0; [void][double]::TryParse(($env:DLER_FINAL_MBPS -replace ',', '.'), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$fM)
$fS    = 0.0; [void][double]::TryParse(($env:DLER_FINAL_S -replace ',', '.'), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$fS)
$fBytes= 0L; [void][int64]::TryParse($env:DLER_FINAL_BYTES, [ref]$fBytes)
$totS  = 0.0; [void][double]::TryParse(($env:DLER_TOTAL_S -replace ',', '.'), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$totS)
$fKind = if ($env:DLER_FINAL_KIND) { $env:DLER_FINAL_KIND } else { '' }

# --- Formatage ---
function Fmt-Size([int64]$b) {
  if ($b -ge 1GB) { '{0:N1} Go' -f ($b/1GB) } elseif ($b -ge 1MB) { '{0:N0} Mo' -f ($b/1MB) }
  elseif ($b -ge 1KB) { '{0:N0} Ko' -f ($b/1KB) } else { "$b o" }
}
function Fmt-Dur([int]$s) {
  if ($s -ge 3600) { '{0}h{1:D2}' -f [int][math]::Floor($s/3600), [int][math]::Floor(($s%3600)/60) }
  elseif ($s -ge 60) { '{0}m{1:D2}' -f [int][math]::Floor($s/60), ($s%60) } else { "${s}s" }
}
function Enc([string]$s){ ($s -replace '&','&amp;') -replace '<','&lt;' -replace '>','&gt;' }

$size  = Fmt-Size $bytes
$durS  = Fmt-Dur $dur
$spd   = '{0:N0} Mo/s' -f $mbps
$gbps  = '{0:N1} Gbps' -f ($mbps*8/1000)
$pct   = if ($segT -gt 0) { [math]::Min(100, [int]($segD*100/$segT)) } else { if ($ok){100}else{0} }
$relE  = Enc $rel
$procLabel = if ($procs -gt 1) { "$procs procs" } else { 'mono' }
$dlSpd  = '{0:N0} Mo/s' -f $dlM
$dlSub  = ('{0} · {1}' -f (Fmt-Size $bytes), (Fmt-Dur ([int]$dlS)))
$fSpd   = if ($fM -gt 0) { '{0:N0} Mo/s' -f $fM } else { 'n/a' }
$fSub   = if ($fBytes -gt 0) { ('{0} · {1}' -f (Fmt-Size $fBytes), (Fmt-Dur ([int]$fS))) } else { (Fmt-Dur ([int]$fS)) }
$fLabel = switch ($fKind) { 'extraction' {'Extraction'} 'relocation' {'Relocation'} 'fluxtendu' {'Flux-tendu'} default {'Écriture finale'} }
$fAcc   = switch ($fKind) { 'relocation' {'#cd91e0'} 'fluxtendu' {'#5dcaa5'} default {'#5dcaa5'} }
$worker = 'x64 · ' + $procs
$totLbl = Fmt-Dur ([int]$totS)
$segTxt = if ($segT -gt 0) { '{0:N0} / {1:N0}' -f $segD, $segT } else { 'n/a' }

if    (-not $ok) { $acc='#ff453a'; $accDim='#3a1d1d'; $stat='&#201;CHEC';        $glyph='&#10005;' }
elseif ($rep)    { $acc='#ff9f0a'; $accDim='#3a2c12'; $stat='R&#201;PAR&#201;';  $glyph='&#9874;'  }
else             { $acc='#30d158'; $accDim='#15331f'; $stat='TERMIN&#201;';      $glyph='&#10003;' }
$now = Get-Date -Format 'dd/MM/yyyy  HH:mm'
# --- Carte HTML (rendue par Edge en PNG @2x) ---
$tile = {
  param($val,$lab,$mono=$true)
  $f = if ($mono) { "font-family:'Cascadia Code','Consolas',monospace" } else { '' }
  "<div style='background:#21262f;border:1px solid #2d333f;border-radius:14px;padding:16px 18px'>" +
  "<div style='font-size:26px;font-weight:600;color:#f2f4f7;$f'>$val</div>" +
  "<div style='font-size:14px;color:#8b929e;margin-top:4px;letter-spacing:.3px'>$lab</div></div>"
}
$html = @"
<!doctype html><html><head><meta charset='utf-8'></head>
<body style='margin:0;width:100vw;height:100vh;background:#0f1115;display:flex;align-items:center;justify-content:center;box-sizing:border-box'>
<div style="width:860px;background:#15181e;border-radius:24px;border:1px solid #262c36;
     box-sizing:border-box;padding:30px 34px;font-family:'Segoe UI Variable','Segoe UI',system-ui,sans-serif;
     border-top:5px solid $acc">
  <div style='display:flex;align-items:center;justify-content:space-between'>
    <div style='display:flex;align-items:center;gap:11px'>
      <div style='width:13px;height:13px;border-radius:50%;background:$acc'></div>
      <span style='font-size:21px;font-weight:700;color:#fff;letter-spacing:1.5px'>DLER</span>
    </div>
    <div style='display:flex;align-items:center;gap:8px;background:$accDim;color:$acc;
         font-size:15px;font-weight:600;padding:7px 15px;border-radius:999px;letter-spacing:.5px'>
      <span style='font-size:16px'>$glyph</span> $stat
    </div>
  </div>
  <div style='font-size:27px;font-weight:600;color:#f6f8fb;margin:20px 0 22px;line-height:1.3;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden'>$relE</div>
  <div style='display:grid;grid-template-columns:1fr 1fr;gap:13px'>
    <div style='background:#1b2530;border:1px solid #243244;border-radius:14px;padding:16px 18px'>
      <div style='font-size:13px;color:#5dcaa5;letter-spacing:.3px;margin-bottom:4px'>&#8595; Download</div>
      <div style="font-size:26px;font-weight:600;color:#f2f4f7;font-family:'Cascadia Code','Consolas',monospace">$dlSpd</div>
      <div style="font-size:13px;color:#79808c;margin-top:4px;font-family:'Cascadia Code',monospace">$dlSub</div>
    </div>
    <div style='background:#21262f;border:1px solid #2d333f;border-radius:14px;padding:16px 18px'>
      <div style='font-size:13px;color:$fAcc;letter-spacing:.3px;margin-bottom:4px'>$fLabel</div>
      <div style="font-size:26px;font-weight:600;color:#f2f4f7;font-family:'Cascadia Code','Consolas',monospace">$fSpd</div>
      <div style="font-size:13px;color:#79808c;margin-top:4px;font-family:'Cascadia Code',monospace">$fSub</div>
    </div>
  </div>
  <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:13px;margin-top:13px'>
    $(& $tile $files 'Fichiers')
    $(& $tile "$conns" 'Connexions')
    $(& $tile $worker 'Worker' $false)
  </div>
  <div style='background:#21262f;border:1px solid #2d333f;border-radius:14px;padding:15px 18px;margin-top:13px'>
    <div style='display:flex;justify-content:space-between;font-size:14px;color:#8b929e;margin-bottom:9px'>
      <span style='letter-spacing:.3px'>Segments v&#233;rifi&#233;s</span>
      <span style="font-family:'Cascadia Code','Consolas',monospace;color:#cdd2da">$segTxt &nbsp; &#183; &nbsp; $gbps</span>
    </div>
    <div style='height:9px;background:#2d333f;border-radius:999px;overflow:hidden'>
      <div style='height:100%;width:$pct%;background:$acc;border-radius:999px'></div>
    </div>
  </div>
  <div style='display:flex;justify-content:space-between;align-items:center;margin-top:14px;
       padding-top:14px;border-top:1px solid #262c36;font-size:13px;color:#6a717c'>
    <span style='letter-spacing:.5px'>NZB Downloader &#183; total $totLbl</span><span>$now</span>
  </div>
</div></body></html>
"@

# --- Rendu PNG via Edge headless ---
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe" }
$card = Join-Path $env:TEMP ("dler-" + [guid]::NewGuid().ToString("N"))
$htmlPath = "$card.html"
$png = "$card.png"
$client = $null
$body = $null
$response = $null
try {
    if (Test-Path -LiteralPath $edge) {
        Set-Content -LiteralPath $htmlPath -Value $html -Encoding UTF8
        $url = ([System.Uri]$htmlPath).AbsoluteUri
        $renderer = Start-Process -FilePath $edge -ArgumentList @('--headless=new','--disable-gpu','--hide-scrollbars',
            '--default-background-color=0f1115ff','--force-device-scale-factor=2',
            ('--screenshot="{0}"' -f $png),'--window-size=920,580',$url) -WindowStyle Hidden -PassThru
        [void]$renderer.WaitForExit(15000)
    }
    $hasCard = Test-Path -LiteralPath $png -PathType Leaf
    if ($preview) {
        if (-not $hasCard) { throw 'Preview unavailable. Check Microsoft Edge.' }
        Write-Output $png
        return
    }

    # Keep identifiers out of command lines and do not log the Telegram reply.
    Add-Type -AssemblyName System.Net.Http
    $client = [System.Net.Http.HttpClient]::new()
    $client.Timeout = [TimeSpan]::FromSeconds(30)
    $body = [System.Net.Http.MultipartFormDataContent]::new()
    $body.Add([System.Net.Http.StringContent]::new($ChatId), 'chat_id')
    $body.Add([System.Net.Http.StringContent]::new('HTML'), 'parse_mode')
    if ($hasCard) {
        $method = 'sendPhoto'
        $photo = [System.Net.Http.ByteArrayContent]::new([IO.File]::ReadAllBytes($png))
        $photo.Headers.ContentType = [System.Net.Http.Headers.MediaTypeHeaderValue]::new('image/png')
        $body.Add($photo, 'photo', 'dler.png')
        $body.Add([System.Net.Http.StringContent]::new("<b>$stat</b> &#183; $relE"), 'caption')
    } else {
        $method = 'sendMessage'
        $body.Add([System.Net.Http.StringContent]::new("$stat - $relE`n$size | $spd | $durS"), 'text')
    }
    $response = $client.PostAsync("https://api.telegram.org/bot$Token/$method", $body).GetAwaiter().GetResult()
    if (-not $response.IsSuccessStatusCode) { throw 'Delivery failed' }
    Write-Output 'DLER notification sent.'
} catch {
    if ($preview) { throw 'DLER preview failed. Check Microsoft Edge.' }
    throw 'DLER notification failed. Check the local settings and network connection.'
} finally {
    if ($null -ne $response) { $response.Dispose() }
    if ($null -ne $body) { $body.Dispose() }
    if ($null -ne $client) { $client.Dispose() }
    Remove-Item -LiteralPath $htmlPath -ErrorAction SilentlyContinue
    if (-not $preview) { Remove-Item -LiteralPath $png -ErrorAction SilentlyContinue }
}
