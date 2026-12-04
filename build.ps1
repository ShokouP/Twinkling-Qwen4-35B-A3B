param(
    [Parameter(Mandatory = $true)] [string] $Source,
    [string] $Tag,
    [switch] $WithWriteback,
    [switch] $WithReread,
    [int] $BuildJobs = 2
)

$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path -LiteralPath $Source).Path
$revision = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'
$patch = Join-Path $PSScriptRoot 'llama-qwen4-loop.patch'
$writeback = Join-Path $PSScriptRoot 'qwen4-loop-mtp-writeback.patch'
$reread = Join-Path $PSScriptRoot 'qwen4-reread.patch'
if ($WithReread) { $WithWriteback = $true }
if (!$Tag) {
    $Tag = if ($WithReread) { 'qwen4-reread:oneshot-v1' } elseif ($WithWriteback) { 'qwen4-loop-local:q4-writeback-mtp-59b7165' } else { 'qwen4-loop-local:59b7165' }
}

function Invoke-Checked {
    param([string] $Program, [string[]] $NativeArgs)
    & $Program @NativeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

$actual = (Invoke-Checked git @('-C', $Source, 'rev-parse', 'HEAD')).Trim()
if ($actual -ne $revision) {
    throw "The source checkout must be at $revision. Found $actual."
}
$hasReread = $false
if (Test-Path -LiteralPath $reread) {
    & git -C $Source apply --reverse --check $reread 2>$null
    $hasReread = $LASTEXITCODE -eq 0
}
& git -C $Source apply --reverse --check $writeback 2>$null
if (!$hasReread -and $LASTEXITCODE -ne 0) {
    & git -C $Source apply --reverse --check $patch 2>$null
    if ($LASTEXITCODE -ne 0) {
        Invoke-Checked git @('-C', $Source, 'apply', '--check', $patch)
        Invoke-Checked git @('-C', $Source, 'apply', $patch)
    }
    if ($WithWriteback) {
        Invoke-Checked git @('-C', $Source, 'apply', '--check', $writeback)
        Invoke-Checked git @('-C', $Source, 'apply', $writeback)
    }
}
if ($WithReread -and !$hasReread) {
    Invoke-Checked git @('-C', $Source, 'apply', '--check', $reread)
    Invoke-Checked git @('-C', $Source, 'apply', $reread)
}

$dockerfile = Join-Path $PSScriptRoot 'Dockerfile'
Invoke-Checked docker @('build', '--file', $dockerfile, '--tag', $Tag, '--build-arg', "BUILD_JOBS=$BuildJobs", $Source)
