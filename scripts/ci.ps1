<#
.SYNOPSIS
  Build the current branch's wheel on GitHub Actions, install it, run the tests and benchmarks,
  and save everything into ONE results file you can paste or attach.

.EXAMPLES
  .\scripts\ci.ps1                                  # current branch: build wheel, install, run pytest
  .\scripts\ci.ps1 -Bench "Correlation matrix of returns"
  .\scripts\ci.ps1 -Bench "Transpose to a new contiguous array,Reshape + transpose of 3-D batch"
  .\scripts\ci.ps1 -Branch main -Bench "Transpose to a new contiguous array"   # baseline numbers
  .\scripts\ci.ps1 -FullCI                          # also start the Linux/3.8/Windows/macOS test workflow
  .\scripts\ci.ps1 -NoInstall                       # only build and report status

  Nothing here publishes to PyPI. It only dispatches wheel.yml / test.yml and downloads the artifact.
#>
[CmdletBinding()]
param(
  [string]$Branch,                 # default: the branch you are on
  [string]$Bench = "",             # comma separated benchmark case names (run_matrix.py --only)
  [int]$Threads = 2,               # pin benchmark threads (2 matches the 2-core reference machine)
  [switch]$FullCI,                 # also run test.yml (all platforms)
  [switch]$NoInstall,              # skip install / pytest / benchmarks
  [switch]$NoTests                 # skip pytest
)

$ErrorActionPreference = "Stop"

function Step($m) { Write-Host "`n== $m" -ForegroundColor Cyan }
function Fail($m) { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

# ---- locate repo, python, branch ---------------------------------------------------------------
$repo = (git rev-parse --show-toplevel 2>$null)
if (-not $repo) { Fail "Run this from inside the rmath repository." }
$repo = $repo.Trim() -replace '/', '\'
Set-Location $repo

$py = Join-Path $repo "venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = (Get-Command python -ErrorAction Stop).Source }

if (-not $Branch) { $Branch = (git rev-parse --abbrev-ref HEAD).Trim() }
$safe = $Branch -replace '[^A-Za-z0-9._-]', '_'
$outDir = Join-Path $repo "ci-results"
New-Item -ItemType Directory -Force $outDir | Out-Null
$report = Join-Path $outDir "$safe.txt"
"rmath CI report  branch=$Branch  $(Get-Date -Format s)" | Out-File $report -Encoding utf8

function Log($m) { Write-Host $m; Add-Content -Path $report -Value $m -Encoding utf8 }

# ---- make sure GitHub has the commit we are about to build -------------------------------------
Step "Checking that '$Branch' is pushed"
git fetch --prune origin 2>&1 | Out-Null
$remoteSha = (git rev-parse "origin/$Branch" 2>$null)
if (-not $remoteSha) { Fail "Branch '$Branch' is not on GitHub. Push it first: git push -u origin $Branch" }
$localSha = (git rev-parse $Branch 2>$null)
if ($localSha -and $localSha.Trim() -ne $remoteSha.Trim()) {
  Write-Host "Warning: local '$Branch' differs from origin. CI builds origin's version ($($remoteSha.Substring(0,7)))." -ForegroundColor Yellow
}
Log "commit: $($remoteSha.Trim())  $((git log -1 --format=%s "origin/$Branch"))"

# ---- dispatch a workflow and wait for its run ----------------------------------------------------
function Start-Workflow([string]$wf) {
  $t0 = (Get-Date).ToUniversalTime().AddSeconds(-5)
  gh workflow run $wf --ref $Branch | Out-Null
  if ($LASTEXITCODE -ne 0) { Fail "Could not dispatch $wf on '$Branch' (is the workflow on that branch / default branch?)." }
  for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 3
    $runs = gh run list --workflow $wf --branch $Branch --event workflow_dispatch -L 5 --json databaseId,createdAt | ConvertFrom-Json
    $new = $runs | Where-Object { [datetime]$_.createdAt -ge $t0 } | Sort-Object createdAt -Descending | Select-Object -First 1
    if ($new) { return $new.databaseId }
  }
  Fail "Dispatched $wf but could not find the run."
}

function Wait-Run([string]$id, [string]$name) {
  Step "Waiting for $name (run $id) - one blocking wait, no polling"
  gh run watch $id --exit-status --interval 20 | Out-Null
  $ok = ($LASTEXITCODE -eq 0)
  if (-not $ok) {
    Log "$name FAILED (run $id). Last lines of the failing step:"
    gh run view $id --log-failed 2>&1 | Select-Object -Last 80 | ForEach-Object { Log $_ }
    Write-Host "`nFailed. Paste $report to whoever is writing the code." -ForegroundColor Red
  } else {
    Log "$name passed (run $id)"
  }
  return $ok
}

$wheelRun = Start-Workflow "wheel.yml"
$testRun  = $null
if ($FullCI) { $testRun = Start-Workflow "test.yml" }

if (-not (Wait-Run $wheelRun "Build wheel")) { exit 1 }

# ---- download + install a fresh wheel (never an old one) -----------------------------------------
if (-not $NoInstall) {
  Step "Downloading wheel from run $wheelRun"
  $dist = Join-Path $repo "dist-ci\$wheelRun"
  if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
  gh run download $wheelRun -n rmath-wheel-windows-x64 -D $dist
  if ($LASTEXITCODE -ne 0) { Fail "Could not download the wheel artifact." }
  $whl = Get-ChildItem $dist -Recurse -Filter *.whl | Select-Object -First 1
  if (-not $whl) { Fail "No .whl in the downloaded artifact." }
  Log "wheel: $($whl.Name)  ($([math]::Round($whl.Length/1MB,2)) MB)"

  Step "Installing"
  & $py -m pip install --force-reinstall --no-deps $whl.FullName 2>&1 | Select-Object -Last 2
  $ver = & $py -I -c "import rmath; print(rmath.__file__)" 2>&1
  Log "imported from: $ver"

  # A running Python process (REPL, IDE, another terminal) can keep the old .pyd locked, so pip may
  # leave it in place without failing. Extract the binary from the wheel, compare it with the
  # installed one and, if they differ, move the locked file aside (Windows allows renaming a loaded
  # .pyd) and put the new one in its place. The same binary is also copied into the repo's own
  # rmath\ folder, so running Python from the repo root uses it too.
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $newPyd = $null; $entryPath = $null
  $zip = [System.IO.Compression.ZipFile]::OpenRead($whl.FullName)
  try {
    $entry = $zip.Entries | Where-Object { $_.FullName -like '*.pyd' } | Select-Object -First 1
    if ($entry) {
      $entryPath = ($entry.FullName -replace '/', '\')
      $newPyd = Join-Path $outDir ([System.IO.Path]::GetFileName($entryPath))
      [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $newPyd, $true)
    }
  } finally { $zip.Dispose() }
  if ($newPyd -and "$ver" -like '*__init__.py') {
    $want = (Get-FileHash $newPyd -Algorithm SHA256).Hash
    $siteDir = Split-Path (Split-Path "$ver")
    $target = Join-Path $siteDir $entryPath
    $have = if (Test-Path $target) { (Get-FileHash $target -Algorithm SHA256).Hash } else { '' }
    if ($have -ne $want) {
      Log "installed binary differs from the wheel (probably locked by a running Python); replacing it"
      try {
        Get-ChildItem (Split-Path $target) -Filter ((Split-Path $target -Leaf) + '.old-*') -ErrorAction SilentlyContinue |
          Remove-Item -ErrorAction SilentlyContinue
        if (Test-Path $target) { Move-Item $target ($target + '.old-' + (Get-Date -Format yyyyMMddHHmmss)) -Force }
        Copy-Item $newPyd $target -Force
      } catch { Fail "Could not replace $target : $_ . Close every Python REPL / IDE / terminal that imported rmath and run ci.ps1 again." }
      if ((Get-FileHash $target -Algorithm SHA256).Hash -ne $want) { Fail "$target still differs from the wheel after replacing it." }
    }
    Log "installed binary matches the wheel: $target"
    $local = Join-Path $repo $entryPath
    if (Test-Path (Split-Path $local)) {
      try { Copy-Item $newPyd $local -Force; Log "also copied to $local" }
      catch { Log "WARNING: could not copy to $local : $_" }
    }
  }

  # ---- pytest, from OUTSIDE the repo root so Python imports the installed wheel ------------------
  if (-not $NoTests) {
    Step "pytest"
    Push-Location $env:TEMP
    $tests = & $py -m pytest (Join-Path $repo "py_test") -q -ra -p no:cacheprovider 2>&1 | Select-Object -Last 25
    Pop-Location
    Log "pytest summary:"
    $tests | ForEach-Object { Log $_ }
  }

  # ---- benchmarks, strictly one case after another ----------------------------------------------
  if ($Bench) {
    Step "Benchmarks (threads=$Threads), sequential"
    Push-Location (Join-Path $repo "benchmarks\heavy")
    $cases = $Bench -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }
    Log "benchmark lines:"
    foreach ($c in $cases) {
      & $py run_matrix.py --threads $Threads --only $c --out (Join-Path $outDir "bench-$safe.json") 2>&1 |
        Where-Object { $_ -match '^\s+\w+\s+.+(rmath|ERROR)' } | ForEach-Object { Log $_ }
    }
    Pop-Location
  }
}

if ($testRun) {
  [void](Wait-Run $testRun "Full test workflow")
}

Write-Host "`nDone. Everything is in: $report" -ForegroundColor Green
