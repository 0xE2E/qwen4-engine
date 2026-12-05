<#
.SYNOPSIS
  Start the qwen4-engine server with the measured profile.

.DESCRIPTION
  Launches llama-server from this engine with the flags and AMB_* switches of the fastest measured profile for
  Qwen4-35B-A3B UD-Q4_K_XL on a 16 GB GPU: copy drafting from the context (gated by its own measured accuracy) with the
  built-in MTP head (2 draft tokens) as the fallback drafter, expert cache in VRAM with all routed
  experts in pinned host RAM, compute buffer and idle KV lent to the expert cache while decoding, sparse-attention selection without a
  materialized mask. 128k context by default.

  -Exact runs without a drafter: the output tokens are then bit-identical to the engine's reference path.
  -NoCopy keeps the MTP drafter but turns copy drafting off.
  -Mmproj <mmproj-F16.gguf> adds image input. The vision encoder then holds no VRAM between images: its weights stay in
  pinned host RAM and each image borrows the idle compute buffer of the text model, so text speed is unchanged.

  Paths come from parameters or from environment variables:
    Q4_BIN     folder that contains llama-server.exe
    Q4_MODEL   Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf (the second part must sit next to it)
    Q4_MMPROJ  mmproj-F16.gguf of the same model repository (optional, same as -Mmproj)

.EXAMPLE
  .\start-qwen4.ps1 -Model D:\models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
.EXAMPLE
  .\start-qwen4.ps1 -Context 90000 -Port 8081 -Exact
.EXAMPLE
  .\start-qwen4.ps1 -Model D:\models\...-00001-of-00002.gguf -Mmproj D:\models\mmproj-F16.gguf
#>
[CmdletBinding()]
param(
    [string]$Bin      = $env:Q4_BIN,
    [string]$Model    = $env:Q4_MODEL,
    [string]$Mmproj   = $env:Q4_MMPROJ,   # vision projector (mmproj-F16.gguf): image input
    [int]   $Context  = 128000,
    [int]   $Port     = 8080,
    [string]$BindHost = '127.0.0.1',
    [switch]$Exact,      # no drafter
    [switch]$NoCopy,     # MTP drafter only, no copy drafting
    [switch]$Stock,      # stock flags, no AMB_* switches, for comparison
    [switch]$DryRun,     # print the command and environment, do not start
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Extra     # passed to llama-server unchanged
)

$ErrorActionPreference = 'Stop'

if (-not $Bin) {
    foreach ($c in 'bin', 'engine\build\bin') {
        $p = Join-Path $PSScriptRoot $c
        if (Test-Path (Join-Path $p 'llama-server.exe')) { $Bin = $p; break }
    }
}
if (-not $Bin -or -not (Test-Path (Join-Path $Bin 'llama-server.exe'))) {
    throw "llama-server.exe not found. Unzip the release into .\bin, or build engine\ and pass -Bin (or set Q4_BIN)."
}
if (-not $Model -or -not (Test-Path $Model)) { throw "Model not found. Pass -Model or set Q4_MODEL." }
if ($Mmproj -and -not (Test-Path $Mmproj)) { throw "Vision projector not found: $Mmproj" }

$args_ = @(
    '--model', $Model, '--host', $BindHost, '--port', $Port,
    '--parallel', '1', '--flash-attn', 'on', '--no-context-shift', '--jinja',
    '-c', $Context, '--fit', 'on', '--fit-ctx', $Context, '--fit-target', '512', '--moe-cache-mib', 'auto'
)
if ($Mmproj) { $args_ += @('--mmproj', $Mmproj) } else { $args_ += '--no-mmproj' }

$envs = [ordered]@{}
if ($Stock) {
    $args_ += @('--ubatch-size', '2048')
} else {
    $args_ += @('--load-mode', 'none', '--lazy-mode', 'off', '--batch-size', '4096', '--ubatch-size', '4096', '--backend-sampling')
    $envs = [ordered]@{
        AMB_MOE_BIGBATCH_BYPASS = '1'; AMB_MOE_BATCH_COPY = '1'; AMB_MOE_BATCH_COPY_BIG = '1'
        AMB_PF_OVERLAP = '1'; AMB_PF_NOSYNC = '1'; AMB_PF_OVERLAP_SLOTS = '4'; AMB_PF_RING_BORROW = '1'
        AMB_FA_SPARSE_MIN_KV = '4096'; AMB_PLE_CONV_SHIFT = '1'; AMB_H2D_ZC = '1'; AMB_MMVQ_F32_SMALLK = '1'
        AMB_QSA_DIRECT = '1'; AMB_ELASTIC_COMPUTE = '1'; AMB_ELASTIC_KV = '1'; AMB_MOE_PUBLISH = '1'
        AMB_HC_POST_SIG = '1'; AMB_MMVQ_SMALLK_MC = '1'; AMB_KPOOL_MASK_THREADS = '8'
    }
    if ($Mmproj) { $envs.AMB_VIS_SWAP = '1'; $envs.AMB_VIS_ONE_BATCH = '1' }
    if (-not $Exact) {
        if ($NoCopy) {
            $args_ += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2')
        } else {
            $args_ += @('--spec-type', 'ngram-simple,draft-mtp', '--spec-draft-n-max', '2',
                        '--spec-ngram-simple-size-n', '3', '--spec-ngram-simple-size-m', '3')
            $envs.AMB_NGRAM_GATE = '0.5'
        }
        $envs.AMB_MTP_CROP = '1'; $envs.AMB_MTP_UBATCH = '512'; $envs.AMB_MTP_SHARED_CACHE = '1'
    }
}
if ($Extra) { $args_ += $Extra }

foreach ($k in $envs.Keys) { Set-Item -Path "env:$k" -Value $envs[$k] }

if ($DryRun) {
    $envs.GetEnumerator() | ForEach-Object { "{0}={1}" -f $_.Key, $_.Value }
    "$(Join-Path $Bin 'llama-server.exe') $($args_ -join ' ')"
    return
}
& (Join-Path $Bin 'llama-server.exe') @args_
