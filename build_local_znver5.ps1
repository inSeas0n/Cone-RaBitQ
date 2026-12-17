<#
.SYNOPSIS
Opt-in local AMD Zen 5 (AVX-512 + GFNI/VBMI) C++20 test build for Cone-RaBitQ.

.DESCRIPTION
Wall 4 invariant: public `CMakeLists.txt` defaults remain portable (`AUTO` -> AVX2 on MSVC),
with `/fp:precise` / `-ffp-contract=off` strictly enforced for 0.0-ULP non-FMA parity.
Pass `-Avx512` on local Zen 5 workstations to compile and run `test_cone_rabitq_scalar`,
`test_cone_rabitq_avx2`, and `test_cone_rabitq_avx512` inside `build/local_znver5`.
#>
[CmdletBinding()]
param(
    [switch]$Avx512,
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$isa = if ($Avx512) { 'AVX512' } else { 'AUTO' }
$buildDir = Join-Path $PSScriptRoot 'build\local_znver5'

$cmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
$cmakeExe = if ($cmakeCmd) { $cmakeCmd.Source } else { $null }
$ctestExe = $null
if (-not $cmakeExe) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsInst = @(& $vswhere -latest -products * -property installationPath)[0]
        if ($vsInst) {
            $cand = Join-Path $vsInst 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
            if (Test-Path $cand) {
                $cmakeExe = $cand
                $ctestExe = Join-Path (Split-Path $cand) 'ctest.exe'
            }
        }
    }
}
if (-not $cmakeExe) {
    throw 'cmake.exe not found on PATH or via vswhere.exe'
}
if (-not $ctestExe) {
    $ctestExe = Join-Path (Split-Path $cmakeExe) 'ctest.exe'
}

Write-Host "[cone-rabitq] Configuring CMake build (CONE_RABITQ_SIMD_ISA=$isa) in $buildDir"
& $cmakeExe -S $PSScriptRoot -B $buildDir -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF "-DCONE_RABITQ_SIMD_ISA=$isa"
& $cmakeExe --build $buildDir --config Release --parallel
if (-not $SkipTests) {
    & $ctestExe --test-dir $buildDir -C Release --output-on-failure
}
