#Requires -Version 5.1
param(
    [ValidateSet("auto", "clang", "gcc", "msvc")]
    [string]$Compiler = "auto",
    [int]$Threads = 0
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$origEnv = @{}
foreach ($entry in [Environment]::GetEnvironmentVariables("Process").GetEnumerator()) {
    $origEnv[$entry.Key] = $entry.Value
}

function Write-Utf8Lines {
    param([string]$Path, [string[]]$Lines, [bool]$Append = $false)
    if ($Append) {
        [System.IO.File]::AppendAllLines($Path, $Lines, $utf8NoBom)
    } else {
        [System.IO.File]::WriteAllLines($Path, $Lines, $utf8NoBom)
    }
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

function Find-ToolPath {
    param([string]$Name, [string[]]$Fallbacks)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    foreach ($p in $Fallbacks) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

function Invoke-NativeChecked {
    param([string]$Exe, [string[]]$ToolArgs)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @ToolArgs 2>&1 | ForEach-Object { $_.ToString() }
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($rc -ne 0) {
        throw "Command failed ($rc): $Exe $($ToolArgs -join ' ')"
    }
}

try {
    $TargetDir = Join-Path $RepoRoot "target"
    $DepsDir = Join-Path $TargetDir "simdjson-bench-deps"
    $SimdIncDir = Join-Path $DepsDir "simdjson"
    $DataDir = Join-Path $DepsDir "jsonexamples"
    $TanukiTargetDir = Join-Path $TargetDir "simdjson-bench-target"
    $SimdExe = Join-Path $DepsDir "simdjson_ref.exe"
    $OutFile = Join-Path $TargetDir "bench_vs_simdjson_windows.txt"

    $SimdCppRef = Join-Path $RepoRoot "scripts\simdjson-bench\simdjson_ref.cpp"
    $SimdLibCpp = Join-Path $SimdIncDir "simdjson.cpp"
    $SimdLibH = Join-Path $SimdIncDir "simdjson.h"
    $CommitFile = Join-Path $SimdIncDir "commit.txt"
    $TanukiManifest = Join-Path $RepoRoot "scripts\simdjson-bench\tanuki_ref\Cargo.toml"

    $RequiredCorpora = @(
        "apache_builds.json", "canada.json", "citm_catalog.json", "github_events.json",
        "gsoc-2018.json", "instruments.json", "marine_ik.json", "mesh.json",
        "mesh.pretty.json", "numbers.json", "random.json", "twitter.json",
        "twitterescaped.json", "update-center.json", "amazon_cellphones.ndjson"
    )

    $needsDeps = (-not (Test-Path $SimdLibCpp)) -or (-not (Test-Path $SimdLibH))
    if (-not $needsDeps) {
        foreach ($c in $RequiredCorpora) {
            if (-not (Test-Path (Join-Path $DataDir $c))) {
                $needsDeps = $true
                break
            }
        }
    }

    if ($needsDeps) {
        Write-Host "Fetching upstream simdjson & simdjson-data into target/simdjson-bench-deps ..." -ForegroundColor Yellow
        New-Item -ItemType Directory -Path $SimdIncDir -Force | Out-Null
        New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
        $tmpFetch = Join-Path $DepsDir ("_fetch_" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $tmpFetch -Force | Out-Null
        try {
            if (-not (Test-Path $SimdLibCpp) -or -not (Test-Path $SimdLibH)) {
                $simdClone = Join-Path $tmpFetch "simdjson"
                Invoke-NativeChecked "git" @("clone", "--depth", "1", "https://github.com/simdjson/simdjson.git", $simdClone) | Out-Null
                Copy-Item (Join-Path $simdClone "singleheader\simdjson.h") $SimdLibH -Force
                Copy-Item (Join-Path $simdClone "singleheader\simdjson.cpp") $SimdLibCpp -Force
                $sha = (& git -C $simdClone rev-parse --short HEAD 2>$null)
                if ($sha) { [System.IO.File]::WriteAllText($CommitFile, "$sha`n", $utf8NoBom) }
            }
            $dataClone = Join-Path $tmpFetch "simdjson-data"
            Invoke-NativeChecked "git" @("clone", "--depth", "1", "https://github.com/simdjson/simdjson-data.git", $dataClone) | Out-Null
            foreach ($c in $RequiredCorpora) {
                $dst = Join-Path $DataDir $c
                if (-not (Test-Path $dst)) {
                    Copy-Item (Join-Path $dataClone "jsonexamples\$c") $dst -Force
                }
            }
        } finally {
            if (Test-Path $tmpFetch) {
                Remove-Item -Recurse -Force $tmpFetch -ErrorAction SilentlyContinue
            }
        }
    }

    $simdCommit = if (Test-Path $CommitFile) { (Get-Content $CommitFile -Raw).Trim() } else { "unknown" }

    # Build simdjson_ref.exe
    $order = if ($Compiler -eq "auto") { @("clang", "gcc", "msvc") } else { @($Compiler) }
    $cxxUsed = $null
    $cxxVer = $null
    $cxxFlagsDesc = $null
    $lastBuildErr = $null

    foreach ($cand in $order) {
        try {
            if ($cand -eq "clang") {
                $clang = Find-ToolPath "clang++" @(
                    "C:\Program Files\LLVM\bin\clang++.exe",
                    "C:\msys64\clang64\bin\clang++.exe",
                    "C:\msys64\ucrt64\bin\clang++.exe"
                )
                if (-not $clang) { throw "clang++ not found" }
                $null = Import-VcVars64
                $clangDir = Split-Path -Parent $clang
                if ($env:PATH -notlike "*$clangDir*") { $env:PATH = "$clangDir;$env:PATH" }
                $flags = @("-O3", "-DNDEBUG", "-std=c++20", "-march=native", "-DSIMDJSON_THREADS_ENABLED=1", "-DBENCH_INCLUDE_SIMDJSON_CPP", "-I$SimdIncDir", $SimdCppRef, "-o", $SimdExe)
                Write-Host "Building simdjson_ref.exe with clang++ (unity build) ..." -ForegroundColor Cyan
                Invoke-NativeChecked $clang $flags | Out-Null
                $cxxUsed = $clang
                $cxxVer = (& $clang --version | Select-Object -First 1)
                $cxxFlagsDesc = "-O3 -DNDEBUG -std=c++20 -march=native -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP"
                break
            }
            elseif ($cand -eq "gcc") {
                $gxx = Find-ToolPath "g++" @(
                    "C:\msys64\ucrt64\bin\g++.exe",
                    "C:\msys64\mingw64\bin\g++.exe"
                )
                if (-not $gxx) { throw "g++ not found" }
                $gxxDir = Split-Path -Parent $gxx
                if ($env:PATH -notlike "*$gxxDir*") { $env:PATH = "$gxxDir;$env:PATH" }
                $flags = @("-O3", "-DNDEBUG", "-std=c++20", "-march=native", "-pthread", "-DSIMDJSON_THREADS_ENABLED=1", "-DBENCH_INCLUDE_SIMDJSON_CPP", "-I$SimdIncDir", $SimdCppRef, "-o", $SimdExe)
                Write-Host "Building simdjson_ref.exe with g++ (unity build) ..." -ForegroundColor Cyan
                Invoke-NativeChecked $gxx $flags | Out-Null
                $cxxUsed = $gxx
                $cxxVer = (& $gxx --version | Select-Object -First 1)
                $cxxFlagsDesc = "-O3 -DNDEBUG -std=c++20 -march=native -pthread -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP"
                break
            }
            elseif ($cand -eq "msvc") {
                if (-not (Import-VcVars64)) { throw "vcvars64.bat not found" }
                $cl = Find-ToolPath "cl" @()
                if (-not $cl) { throw "cl.exe not found after vcvars64" }
                $objDir = Join-Path $DepsDir "obj\"
                New-Item -ItemType Directory -Path $objDir -Force | Out-Null
                $flags = @("/nologo", "/O2", "/DNDEBUG", "/std:c++20", "/EHsc", "/arch:AVX512", "/DSIMDJSON_THREADS_ENABLED=1", "/DBENCH_INCLUDE_SIMDJSON_CPP", "/I$SimdIncDir", "/Fo$objDir", "/Fe:$SimdExe", $SimdCppRef)
                Write-Host "Building simdjson_ref.exe with MSVC cl.exe (unity build) ..." -ForegroundColor Cyan
                Invoke-NativeChecked $cl $flags | Out-Null
                $cxxUsed = $cl
                $prevEap = $ErrorActionPreference
                $ErrorActionPreference = "Continue"
                $cxxVer = ((& $cl 2>&1) | Select-Object -First 1).ToString()
                $ErrorActionPreference = $prevEap
                $cxxFlagsDesc = "/O2 /DNDEBUG /std:c++20 /EHsc /arch:AVX512 /DSIMDJSON_THREADS_ENABLED=1 /DBENCH_INCLUDE_SIMDJSON_CPP"
                break
            }
        } catch {
            $lastBuildErr = $_.Exception.Message
            Write-Host "Compiler '$cand' failed/skipped: $lastBuildErr" -ForegroundColor DarkYellow
        }
    }

    if (-not $cxxUsed -or -not (Test-Path $SimdExe)) {
        throw "Failed to build simdjson_ref.exe (last error: $lastBuildErr)"
    }

    # Build tanuki_ref.exe
    Ensure-MsvcLinker
    $env:RUSTFLAGS = if ($origEnv.ContainsKey("RUSTFLAGS") -and $origEnv["RUSTFLAGS"]) {
        $origEnv["RUSTFLAGS"]
    } else {
        "-C target-cpu=native"
    }
    Write-Host "Building tanuki_ref.exe with RUSTFLAGS='$env:RUSTFLAGS' ..." -ForegroundColor Cyan
    try {
        Invoke-NativeChecked "cargo" @("build", "--release", "--manifest-path", $TanukiManifest, "--target-dir", $TanukiTargetDir) | ForEach-Object { Write-Host $_ }
    } catch {
        if ($env:RUSTFLAGS -eq "-C target-cpu=native") {
            Write-Host "rustc crashed under '-C target-cpu=native' ThinLTO; retrying with '-C target-cpu=x86-64-v3' (runtime AVX-512 dispatch still active) ..." -ForegroundColor DarkYellow
            $env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
            Invoke-NativeChecked "cargo" @("build", "--release", "--manifest-path", $TanukiManifest, "--target-dir", $TanukiTargetDir) | ForEach-Object { Write-Host $_ }
        } else {
            throw
        }
    }
    $TanukiExe = Join-Path $TanukiTargetDir "release\tanuki_ref.exe"
    if (-not (Test-Path $TanukiExe)) {
        throw "tanuki_ref.exe not found at $TanukiExe"
    }

    # Write SYSTEM INFO header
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
        "simdjson commit: $simdCommit"
        "simdjson C++ compiler: $cxxUsed ($cxxVer)"
        "simdjson C++ flags: $cxxFlagsDesc"
        ""
    )
    Write-Utf8Lines -Path $OutFile -Lines $header -Append:$false
    $header | ForEach-Object { Write-Host $_ }

    function Invoke-LoggedBench {
        param([string]$Title, [string]$Exe, [string[]]$BenchArgs)
        $banner = "=== $Title ==="
        Write-Utf8Lines -Path $OutFile -Lines @($banner) -Append:$true
        Write-Host $banner -ForegroundColor Cyan

        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $Exe @BenchArgs 2>&1 | ForEach-Object {
                $line = $_.ToString()
                Write-Host $line
                Write-Utf8Lines -Path $OutFile -Lines @($line) -Append:$true
            }
            $rc = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($rc -ne 0) {
            throw "Benchmark '$Title' exited with code $rc"
        }
        Write-Utf8Lines -Path $OutFile -Lines @("") -Append:$true
        Write-Host ""
    }

    $BenchArgs = @($DataDir, $DataDir)
    if ($Threads -gt 0) {
        $BenchArgs += @("--threads", "$Threads")
    }
    Invoke-LoggedBench "simdjson_ref" $SimdExe $BenchArgs
    Invoke-LoggedBench "tanuki_ref" $TanukiExe $BenchArgs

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
