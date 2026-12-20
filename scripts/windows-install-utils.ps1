# Shared by the installer and its filesystem failure-path tests.
function Get-StemgenRTBundleInventory {
    param([string]$Bundle, [string]$ProjectRoot)
    if (-not (Test-Path -LiteralPath $Bundle -PathType Container)) {
        throw "VST3 bundle not found: $Bundle"
    }
    $contract = Get-Content -LiteralPath (Join-Path $ProjectRoot 'balanced/model.json') -Raw | ConvertFrom-Json
    $resources = Join-Path $Bundle 'Contents/Resources'
    $manifest = Join-Path $resources 'Balanced/manifest.json'
    if (-not (Test-Path -LiteralPath $manifest -PathType Leaf) -or
        (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash -ne $contract.manifest) {
        throw 'The packaged Balanced manifest is missing or changed'
    }
    if ((Test-Path -LiteralPath (Join-Path $Bundle 'Contents/x86_64-win/onnxruntime.dll')) -or
        (Test-Path -LiteralPath (Join-Path $resources 'model.onnx')) -or
        (Test-Path -LiteralPath (Join-Path $resources 'model.onnx.data')) -or
        (Test-Path -LiteralPath (Join-Path $resources 'parallel'))) {
        throw 'Found a mixture of current and previous plug-in files'
    }
    foreach ($relative in @('Contents/x86_64-win/StemgenRT.vst3', 'Contents/Resources/moduleinfo.json',
                           'Contents/Resources/licenses/StemgenRT-MIT.txt', 'Contents/Resources/licenses/AGPL-3.0.txt',
                           'Contents/Resources/licenses/JUCE-NOTICES.txt', 'Contents/Resources/licenses/WEIGHTS-LICENSE.md',
                           'Contents/Resources/licenses/CC-BY-NC-SA-4.0.txt', 'Contents/Resources/licenses/README.txt')) {
        $path = Join-Path $Bundle $relative
        if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -eq 0) {
            throw "Required plugin/runtime file or notice missing or empty: $path"
        }
    }
    # The Steinberg manifest allows trailing commas. Check the fields directly
    # for compatibility with Windows PowerShell as well as newer PowerShell.
    $module = Get-Content -LiteralPath (Join-Path $resources 'moduleinfo.json') -Raw
    $version = [regex]::Escape($contract.release.Substring(1))
    if ($module -cnotmatch ('"Version"\s*:\s*"' + $version + '"') -or
        $module -cnotmatch '"Name"\s*:\s*"StemgenRT"' -or
        $module -cnotmatch '"CID"\s*:\s*"ABCDEF019182FAEB537765655374656D"') {
        throw 'The VST3 identifier, name or release version differs'
    }
    $modelDirectory = Join-Path $resources 'Balanced'
    if (@(Get-ChildItem -LiteralPath $modelDirectory -Force).Count -ne 3) {
        throw 'The model directory should contain exactly three files'
    }
    foreach ($name in @('network.dat', 'head.dat')) {
        $entry = $contract.model.files.$name
        $path = Join-Path $modelDirectory $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or
            (Get-Item -LiteralPath $path).Length -ne $entry.bytes -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $entry.sha256) {
            throw "Model identity differs: $path"
        }
    }
    $root = (Get-Item -LiteralPath $Bundle -Force).FullName.TrimEnd('\', '/')
    $items = @((Get-Item -LiteralPath $Bundle -Force)) + @(Get-ChildItem -LiteralPath $Bundle -Recurse -Force)
    if (@($items | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) {
        throw 'Install a complete bundle without reparse points'
    }
    # Check every copied file, including the plug-in binary, model and manifest.
    @($items | Where-Object { -not $_.PSIsContainer } | ForEach-Object {
        $_.FullName.Substring($root.Length + 1) + ':' + (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
    } | Sort-Object)
}

function Install-StemgenRTBundle {
    param([string]$Source, [string]$DestinationDirectory, [string]$ProjectRoot)
    $expected = @(Get-StemgenRTBundleInventory -Bundle $Source -ProjectRoot $ProjectRoot)
    $sourcePath = (Get-Item -LiteralPath $Source).FullName.TrimEnd('\', '/')
    $destination = Join-Path ([IO.Path]::GetFullPath($DestinationDirectory)) 'StemgenRT.vst3'
    if ($destination.Equals($sourcePath, [StringComparison]::OrdinalIgnoreCase) -or
        $destination.StartsWith($sourcePath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The installation destination must be outside the source bundle'
    }
    New-Item -ItemType Directory -Path $DestinationDirectory -Force -ErrorAction Stop | Out-Null
    $stagingRoot = Join-Path $DestinationDirectory ('.stemgenrt-install-' + [guid]::NewGuid().ToString('N'))
    $backupRoot = Join-Path $DestinationDirectory ('.stemgenrt-backup-' + [guid]::NewGuid().ToString('N'))
    $staged = Join-Path $stagingRoot 'StemgenRT.vst3'
    $backup = Join-Path $backupRoot 'StemgenRT.vst3'
    $previousMoved = $false
    try {
        New-Item -ItemType Directory -Path $stagingRoot -ErrorAction Stop | Out-Null
        Copy-Item -LiteralPath $Source -Destination $staged -Recurse -Force -ErrorAction Stop
        $actual = @(Get-StemgenRTBundleInventory -Bundle $staged -ProjectRoot $ProjectRoot)
        if (Compare-Object -ReferenceObject $expected -DifferenceObject $actual) {
            throw 'Staged bundle differs from the verified source'
        }
        if (Test-Path -LiteralPath $destination) {
            New-Item -ItemType Directory -Path $backupRoot -ErrorAction Stop | Out-Null
            Move-Item -LiteralPath $destination -Destination $backup -ErrorAction Stop
            $previousMoved = $true
        }
        try {
            Move-Item -LiteralPath $staged -Destination $destination -ErrorAction Stop
        } catch {
            $promotionError = $_
            if ($previousMoved) {
                try {
                    Move-Item -LiteralPath $backup -Destination $destination -ErrorAction Stop
                    $previousMoved = $false
                } catch {
                    throw "Installation and rollback failed. The previous bundle is preserved at $backup. $promotionError"
                }
            }
            throw $promotionError
        }
        if ($previousMoved) {
            Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction Stop
            $previousMoved = $false
        }
    } finally {
        if (Test-Path -LiteralPath $stagingRoot) {
            Remove-Item -LiteralPath $stagingRoot -Recurse -Force
        }
        if (-not $previousMoved -and (Test-Path -LiteralPath $backupRoot)) {
            Remove-Item -LiteralPath $backupRoot -Force
        }
    }
    Write-Host "Installed verified bundle: $destination"
}
