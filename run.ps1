[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Arguments
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$userHome = [Environment]::GetFolderPath("UserProfile")
Push-Location $projectRoot

try {
    if ($null -eq $Arguments) {
        $Arguments = @()
    }
    if ($Arguments.Count -eq 0) {
        $Arguments = @(Join-Path (Join-Path $userHome "Downloads") "shelf_1.jpeg")
    }

    $scriptName = "detect.py"
    if ($Arguments.Count -gt 0) {
        switch ($Arguments[0]) {
            "--train" { $scriptName = "train.py" }
            "--prepare-source" { $scriptName = "prepare_source.py" }
            "--panel" { $scriptName = "panel.py" }
            "--yolo-to-coco" { $scriptName = "yolo_to_coco.py" }
            "--mobile-export" { $scriptName = "mobile_export.py" }
            default { break }
        }
        if ($scriptName -ne "detect.py" -or $Arguments[0] -in @(
                "--train", "--prepare-source", "--panel", "--yolo-to-coco", "--mobile-export")) {
            $Arguments = @($Arguments | Select-Object -Skip 1)
        }
    }

    $venv = Join-Path $projectRoot ".venv"
    $python = Join-Path $venv "Scripts/python.exe"
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if ($null -ne $launcher) {
            & $launcher.Source -3.11 -m venv $venv
        } else {
            $launcher = Get-Command python -ErrorAction SilentlyContinue
            if ($null -eq $launcher) {
                throw "Nie znaleziono py ani python. Zainstaluj Python 3.11."
            }
            & $launcher.Source -m venv $venv
        }
    }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Nie udało się utworzyć środowiska $venv."
    }

    $requirements = Join-Path $projectRoot "requirements.txt"
    $installed = Join-Path $venv "installed.txt"
    $needsInstall = -not (Test-Path -LiteralPath $installed -PathType Leaf)
    if (-not $needsInstall) {
        $needsInstall = ((Get-Content -LiteralPath $requirements -Raw) -ne (Get-Content -LiteralPath $installed -Raw))
    }
    if ($needsInstall) {
        & $python -m pip install -r $requirements
        if ($LASTEXITCODE -ne 0) {
            throw "Instalacja zależności nie powiodła się."
        }
        Copy-Item -LiteralPath $requirements -Destination $installed -Force
    }

    & $python $scriptName @Arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
