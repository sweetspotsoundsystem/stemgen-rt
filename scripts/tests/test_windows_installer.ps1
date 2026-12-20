param([string]$TestRoot = (Join-Path ([IO.Path]::GetTempPath()) ('stemgenrt-install-test-' + [guid]::NewGuid().ToString('N'))))
$ErrorActionPreference = 'Stop'
. (Join-Path (Split-Path -Parent $PSScriptRoot) 'windows-install-utils.ps1')

# Inject failures in the same filesystem operations the installer uses. Tests
# operate only on tiny synthetic bundles under a new temporary directory.
$script:FaultMode = ''
function Copy-Item {
    [CmdletBinding()]
    param([string]$LiteralPath, [string]$Destination, [switch]$Recurse, [switch]$Force)
    if ($script:FaultMode -eq 'copy') { throw 'injected copy failure' }
    Microsoft.PowerShell.Management\Copy-Item @PSBoundParameters
    if ($script:FaultMode -eq 'staged_binary') {
        Set-Content -LiteralPath (Join-Path $Destination 'Contents/x86_64-win/StemgenRT.vst3') -Value 'corrupt copy'
    }
}
function Move-Item {
    [CmdletBinding()]
    param([string]$LiteralPath, [string]$Destination)
    if ($script:FaultMode -in @('promotion', 'rollback') -and $LiteralPath.Contains('.stemgenrt-install-')) {
        throw 'injected promotion failure'
    }
    if ($script:FaultMode -eq 'rollback' -and $LiteralPath.Contains('.stemgenrt-backup-')) {
        throw 'injected rollback failure'
    }
    Microsoft.PowerShell.Management\Move-Item @PSBoundParameters
}
function Assert-True($condition, $message) {
    if (-not $condition) { throw $message }
}
if (Test-Path -LiteralPath $TestRoot) { throw 'Use a new test allocation' }
New-Item -ItemType Directory -Path $TestRoot | Out-Null
try {
    foreach ($case in @('fresh', 'upgrade', 'missing_bundle', 'missing_runtime', 'missing_notice', 'missing_juce_notice', 'corrupt_model', 'stale_runtime', 'wrong_manifest', 'extra_data', 'stale_version', 'wrong_id', 'copy', 'staged_binary', 'promotion', 'rollback')) {
        $script:FaultMode = ''
        $root = Join-Path $TestRoot $case
        $source = Join-Path $root 'source/StemgenRT.vst3'
        $dest = Join-Path $root 'installed'
        $installed = Join-Path $dest 'StemgenRT.vst3'
        foreach ($relative in @('source/StemgenRT.vst3/Contents/x86_64-win', 'source/StemgenRT.vst3/Contents/Resources/Balanced', 'balanced')) {
            New-Item -ItemType Directory -Path (Join-Path $root $relative) -Force | Out-Null
        }
        Set-Content -LiteralPath (Join-Path $source 'Contents/x86_64-win/StemgenRT.vst3') -Value 'new plugin'
        $module = '{"Name":"StemgenRT","Version":"0.9.0","Classes":[{"CID":"ABCDEF019182FAEB537765655374656D",},],}'
        if ($case -eq 'stale_version') { $module = $module.Replace('0.9.0', '0.8.0') }
        if ($case -eq 'wrong_id') { $module = $module.Replace('ABCDEF01', 'FFFFFFFF') }
        Set-Content -LiteralPath (Join-Path $source 'Contents/Resources/moduleinfo.json') -Value $module
        New-Item -ItemType Directory -Path (Join-Path $source 'Contents/Resources/licenses') | Out-Null
        foreach ($notice in @('StemgenRT-MIT.txt', 'AGPL-3.0.txt', 'JUCE-NOTICES.txt', 'WEIGHTS-LICENSE.md', 'CC-BY-NC-SA-4.0.txt', 'README.txt')) {
            Set-Content -LiteralPath (Join-Path $source ('Contents/Resources/licenses/' + $notice)) -Value 'notice fixture'
        }
        $records = @{}
        foreach ($file in @('network.dat', 'head.dat')) {
            $path = Join-Path $source ('Contents/Resources/Balanced/' + $file)
            Set-Content -LiteralPath $path -Value $file
            $records[$file] = @{bytes = (Get-Item -LiteralPath $path).Length; sha256 = (Get-FileHash -LiteralPath $path).Hash}
        }
        $manifest = Join-Path $source 'Contents/Resources/Balanced/manifest.json'
        @{files = $records} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifest
        @{release = 'v0.9.0'; manifest = (Get-FileHash -LiteralPath $manifest).Hash; model = @{files = $records}} |
            ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $root 'balanced/model.json')
        if ($case -ne 'fresh') {
            New-Item -ItemType Directory -Path $installed -Force | Out-Null
            Set-Content -LiteralPath (Join-Path $installed 'old.txt') -Value 'old plugin'
        }
        if ($case -eq 'missing_bundle') { Remove-Item -LiteralPath $source -Recurse -Force }
        if ($case -eq 'missing_runtime') { Remove-Item -LiteralPath (Join-Path $source 'Contents/Resources/Balanced/head.dat') }
        if ($case -eq 'missing_notice') { Remove-Item -LiteralPath (Join-Path $source 'Contents/Resources/licenses/WEIGHTS-LICENSE.md') }
        if ($case -eq 'missing_juce_notice') { Remove-Item -LiteralPath (Join-Path $source 'Contents/Resources/licenses/JUCE-NOTICES.txt') }
        if ($case -eq 'corrupt_model') { Set-Content -LiteralPath (Join-Path $source 'Contents/Resources/Balanced/network.dat') -Value 'bad weights' }
        if ($case -eq 'stale_runtime') { Set-Content -LiteralPath (Join-Path $source 'Contents/x86_64-win/onnxruntime.dll') -Value 'old' }
        if ($case -eq 'wrong_manifest') { Set-Content -LiteralPath $manifest -Value 'different' }
        if ($case -eq 'extra_data') { Set-Content -LiteralPath (Join-Path $source 'Contents/Resources/Balanced/extra') -Value 'different' }
        $script:FaultMode = $case
        $failed = $false
        try { Install-StemgenRTBundle -Source $source -DestinationDirectory $dest -ProjectRoot $root }
        catch { $failed = $true }
        if ($case -in @('fresh', 'upgrade')) {
            Assert-True (-not $failed) "$case unexpectedly failed"
            Assert-True (-not (Test-Path -LiteralPath (Join-Path $installed 'old.txt'))) 'Old files leaked into the new bundle'
            $null = Get-StemgenRTBundleInventory -Bundle $installed -ProjectRoot $root
        } elseif ($case -eq 'rollback') {
            Assert-True $failed 'Rollback failure was not reported'
            $saved = @(Get-ChildItem -LiteralPath $dest -Directory -Force -Filter '.stemgenrt-backup-*')
            Assert-True ($saved.Count -eq 1) 'Previous bundle backup was lost'
            Assert-True (Test-Path -LiteralPath (Join-Path $saved[0].FullName 'StemgenRT.vst3/old.txt')) 'Previous bundle is not recoverable'
        } else {
            Assert-True $failed "$case must fail"
            Assert-True ((Get-Content -LiteralPath (Join-Path $installed 'old.txt') -Raw).Trim() -eq 'old plugin') 'Previous installation changed'
        }
        Assert-True (@(Get-ChildItem -LiteralPath $dest -Force -Filter '.stemgenrt-install-*').Count -eq 0) 'Staging directory leaked'
        if ($case -ne 'rollback') {
            Assert-True (@(Get-ChildItem -LiteralPath $dest -Force -Filter '.stemgenrt-backup-*').Count -eq 0) 'Backup directory leaked'
        }
        Write-Host "PASS: $case"
    }
} finally {
    $script:FaultMode = ''
    Remove-Item -LiteralPath $TestRoot -Recurse -Force
}
