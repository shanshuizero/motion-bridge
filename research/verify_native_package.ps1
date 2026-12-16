param(
    [Parameter(Mandatory)] [string] $Engine,
    [Parameter(Mandatory)] [string] $Corpus,
    [Parameter(Mandatory)] [string] $Installer
)
$ErrorActionPreference = 'Stop'
$engineDir = (Resolve-Path -LiteralPath $Engine).Path
$corpusDir = (Resolve-Path -LiteralPath $Corpus).Path
$installerFile = Get-Item -LiteralPath $Installer
$packageDir = $installerFile.DirectoryName
$manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $corpusDir 'manifest.json') | ConvertFrom-Json
$longest = $manifest.cases | Sort-Object frames -Descending | Select-Object -First 1
$cases = [ordered]@{}
foreach ($prefix in @('P663978','ANI_','run5_jlll_1')) {
    $fixture = @(Get-ChildItem -Directory (Join-Path $corpusDir 'verified-jobs') -Filter "$prefix*")
    if ($fixture.Count -ne 1) { throw "Missing unique regression fixture $prefix" }
    $inputs = Get-Content -Raw -Encoding UTF8 (Join-Path $fixture[0].FullName 'job.json') | ConvertFrom-Json
    $inputs.PSObject.Properties.Remove('forecast')
    $cases[$prefix] = $inputs
}
$cases['long'] = @{source=(Join-Path $manifest.library $longest.source); ground_y_m=0}
$expected = @{P663978='repaired'; ANI_='unchanged'; run5_jlll_1='review'}
$run = Join-Path $packageDir ('worker-' + [Guid]::NewGuid().ToString('N').Substring(0,8))
$utf8 = New-Object System.Text.UTF8Encoding($false)
$results = @()
foreach ($item in $cases.GetEnumerator()) {
    $job = Join-Path $run $item.Key
    [void][IO.Directory]::CreateDirectory((Join-Path $job 'staging'))
    $request = @{action='native_repair'; inputs=$item.Value}
    [IO.File]::WriteAllText((Join-Path $job 'request.json'), ($request | ConvertTo-Json -Depth 10), $utf8)
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -WindowStyle Hidden -WorkingDirectory $engineDir -FilePath (Join-Path $engineDir 'python/python.exe') -ArgumentList @('-s','-E','-B','-m','product.service','worker', ('"' + $job + '"')) -RedirectStandardError (Join-Path $job 'stderr.log') -RedirectStandardOutput (Join-Path $job 'stdout.log') -PassThru
    $peak = 0L
    $cpu = 0.0
    while (!$proc.WaitForExit(100)) {
        $proc.Refresh()
        if (!$proc.HasExited) {
            $peak = [Math]::Max($peak,$proc.PeakWorkingSet64)
            $cpu = [Math]::Max($cpu,$proc.TotalProcessorTime.TotalSeconds)
        }
    }
    $clock.Stop()
    if ($proc.ExitCode -ne 0) { throw "Packaged worker failed. See $job/stderr.log" }
    $stage = Join-Path $job 'staging'
    $q = Get-Content -Raw -Encoding UTF8 (Join-Path $stage 'quality.json') | ConvertFrom-Json
    if ($expected.ContainsKey($item.Key) -and $q.decision -ne $expected[$item.Key]) { throw "Unexpected decision for $job" }
    if (!(Test-Path -LiteralPath (Join-Path $stage 'forecast.npz'))) { throw "Missing packaged inference $job" }
    $srcSha = (Get-FileHash -LiteralPath $item.Value.source).Hash.ToLower()
    if ($srcSha -ne $q.source_sha256) { throw "Source hash mismatch $job" }
    $fbx = Join-Path $stage 'repaired.fbx'
    if ($q.decision -in @('unchanged','repaired')) {
        if ((Get-FileHash -LiteralPath $fbx).Hash -ne $q.output_sha256) {throw "Output hash mismatch $job"}
        if ($q.decision -eq 'unchanged' -and $srcSha -ne $q.output_sha256) {throw "Unchanged output differs $job"}
    } elseif (Test-Path -LiteralPath $fbx) {throw "Unexpected FBX on review $job"}
    $results += [ordered]@{source=$item.Value.source;frames=$q.frames;decision=$q.decision;reason=$q.reason;source_sha256=$srcSha;output_sha256=$q.output_sha256;quality=(Join-Path $stage 'quality.json');forecast=(Join-Path $stage 'forecast.npz');wall_seconds=$clock.Elapsed.TotalSeconds;cpu_seconds_sampled=$cpu;peak_working_set_sampled_bytes=$peak}
    Write-Output "$($item.Key) $($q.decision) $($q.frames) frames"
}
$report = [ordered]@{installer=$installerFile.Name;installer_sha256=(Get-FileHash -LiteralPath $installerFile.FullName).Hash.ToLower();bytes=$installerFile.Length;engine=$engineDir;cases=$results}
[IO.File]::WriteAllText((Join-Path $packageDir 'verification.json'), ($report | ConvertTo-Json -Depth 8), $utf8)
