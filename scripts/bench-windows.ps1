#Requires -Version 5.1
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$origEnv = @{}
foreach ($entry in [Environment]::GetEnvironmentVariables("Process").GetEnumerator()) {
    $origEnv[$entry.Key] = $entry.Value
}

function Import-VcVars64 {
    $candidates = @()
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        try {
            $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            if ($inst) {
                $candidates += (Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat")
            }
        } catch {}
    }
    $candidates += @(
        "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    $vcvars = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $vcvars) {
        return $false
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $envLines = & cmd.exe /d /s /c "`"$vcvars`" >nul 2>&1 && set"
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($rc -ne 0) {
        return $false
    }
    foreach ($line in $envLines) {
        $idx = $line.IndexOf('=')
        if ($idx -gt 0) {
            $k = $line.Substring(0, $idx)
            $v = $line.Substring($idx + 1)
            [Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
    return $true
}

function Test-NonMsvcLinkPath {
    param([string]$PathValue)
    if (-not $PathValue) { return $true }
    return ($PathValue -match 'coreutils|[\\/]Git[\\/]usr[\\/]bin|[\\/]msys\d*[\\/]|[\\/]cygwin|[\\/]usr[\\/]bin')
}

function Find-MsvcLinkFallback {
    $roots = @()
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        try {
            $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            if ($inst) { $roots += $inst }
        } catch {}
    }
    $roots += @(
        "C:\Program Files\Microsoft Visual Studio\18\Community",
        "C:\Program Files\Microsoft Visual Studio\18\Professional",
        "C:\Program Files\Microsoft Visual Studio\18\Enterprise",
        "C:\Program Files\Microsoft Visual Studio\18\BuildTools",
        "C:\Program Files\Microsoft Visual Studio\2022\Community",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
    )
    foreach ($root in ($roots | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique)) {
        $msvcBase = Join-Path $root "VC\Tools\MSVC"
        if (Test-Path $msvcBase) {
            $found = Get-ChildItem -Path $msvcBase -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending |
                ForEach-Object { Join-Path $_.FullName "bin\Hostx64\x64\link.exe" } |
                Where-Object { Test-Path $_ } |
                Select-Object -First 1
            if ($found) { return $found }
        }
    }
    return $null
}

function Ensure-MsvcLinker {
    $cmd = Get-Command "link.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    $curLink = if ($cmd) { $cmd.Source } else { $null }
    $needVc = (-not $curLink) -or (Test-NonMsvcLinkPath $curLink) -or (-not $env:VCToolsInstallDir) -or (-not $env:LIB)
    if ($needVc) {
        $null = Import-VcVars64
        $cmd = Get-Command "link.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        $curLink = if ($cmd) { $cmd.Source } else { $null }
    }
    $msvcLink = $null
    if ($env:VCToolsInstallDir) {
        $cand = Join-Path $env:VCToolsInstallDir "bin\Hostx64\x64\link.exe"
        if (Test-Path $cand) { $msvcLink = $cand }
    }
    if (-not $msvcLink -and $curLink -and (-not (Test-NonMsvcLinkPath $curLink))) {
        $msvcLink = $curLink
    }
    if (-not $msvcLink) {
        $msvcLink = Find-MsvcLinkFallback
    }
    if ($msvcLink) {
        $msvcBin = Split-Path -Parent $msvcLink
        $env:PATH = "$msvcBin;$env:PATH"
        $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $msvcLink
    } elseif ($curLink -and (Test-NonMsvcLinkPath $curLink)) {
        throw "Found non-MSVC link.exe at '$curLink' and could not locate MSVC link.exe."
    }
}

try {
    $TargetDir = Join-Path $RepoRoot "target"
    if (-not (Test-Path $TargetDir)) {
        New-Item -ItemType Directory -Path $TargetDir | Out-Null
    }
    $OutFile = Join-Path $TargetDir "bench_windows.txt"
    Ensure-MsvcLinker
    $env:RUSTFLAGS = "-C target-cpu=native"

    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name, NumberOfCores, NumberOfLogicalProcessors
    $os = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 Caption, Version, BuildNumber
    $rustcVer = (& rustc --version) 2>&1
    $cargoVer = (& cargo --version) 2>&1
    $gitHead = (& git rev-parse --short HEAD) 2>&1

    $header = @(
        "=== SYSTEM INFO ==="
        "Timestamp (UTC): $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
        "OS: $($os.Caption) ($($os.Version), build $($os.BuildNumber))"
        "CPU: $($cpu.Name) ($($cpu.NumberOfCores) cores / $($cpu.NumberOfLogicalProcessors) logical)"
        "rustc: $rustcVer"
        "cargo: $cargoVer"
        "git HEAD: $gitHead"
        "RUSTFLAGS: $env:RUSTFLAGS"
        ""
    )
    [System.IO.File]::WriteAllLines($OutFile, $header, $utf8NoBom)
    $header | ForEach-Object { Write-Host $_ }

    function Invoke-Bench {
        param(
            [string]$Title,
            [string[]]$CargoArgs
        )
        $banner = "=== $Title ==="
        [System.IO.File]::AppendAllLines($OutFile, [string[]]@($banner), $utf8NoBom)
        Write-Host $banner -ForegroundColor Cyan

        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & cargo @CargoArgs 2>&1 | ForEach-Object {
                $line = $_.ToString()
                Write-Host $line
                [System.IO.File]::AppendAllLines($OutFile, [string[]]@($line), $utf8NoBom)
            }
            $rc = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($rc -ne 0) {
            throw "Command failed ($rc): cargo $($CargoArgs -join ' ')"
        }
        [System.IO.File]::AppendAllLines($OutFile, [string[]]@(""), $utf8NoBom)
        Write-Host ""
    }

    Invoke-Bench "throughput_probe (1T/MT Stage 1)" @("test", "--release", "--", "throughput_probe", "--ignored", "--nocapture")
    Invoke-Bench "json_bench" @("run", "--release", "--example", "json_bench")
    Invoke-Bench "tesla_bench" @("run", "--release", "--example", "tesla_bench")
    Invoke-Bench "venturi_bench" @("run", "--release", "--example", "venturi_bench")
    Invoke-Bench "graph_bench (bpath)" @("run", "--release", "--features", "graph", "--example", "graph_bench")
    Invoke-Bench "graph_bench (bpath-simd)" @("run", "--release", "--features", "graph-simd", "--example", "graph_bench")

    Write-Host "Done! Results saved to: $OutFile" -ForegroundColor Green
}
finally {
    if ($origEnv) {
        $curKeys = @([Environment]::GetEnvironmentVariables("Process").Keys)
        foreach ($k in $curKeys) {
            if (-not $origEnv.ContainsKey($k)) {
                [Environment]::SetEnvironmentVariable($k, $null, "Process")
            }
        }
        foreach ($entry in $origEnv.GetEnumerator()) {
            [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, "Process")
        }
    }
    Pop-Location
}
