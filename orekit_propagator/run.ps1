param(
    [ValidateSet('check', 'fit-check', 'plan', 'pilot', 'run', 'comparison', 'ablation', 'report', 'all')]
    [string]$Command = 'check',
    [string]$Model,
    [ValidateSet('10', '100')]
    [string]$Sample,
    [string]$Scenario,
    [switch]$DryRun,
    [switch]$AllStarts
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$projectDirectory = $PSScriptRoot
$localPython = Join-Path $projectDirectory '.venv/Scripts/python.exe'
$parentPython = Join-Path (Split-Path -Parent $projectDirectory) '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $localPython) {
    $studyPython = $localPython
} elseif (Test-Path -LiteralPath $parentPython) {
    $studyPython = $parentPython
} else {
    throw 'Python environment not found. See README.md for installation.'
}
Push-Location -LiteralPath $projectDirectory
try {
    if ($Command -ne 'check' -and -not $Sample) {
        throw 'Specify -Sample 10 or -Sample 100.'
    }
    if ($Command -ne 'run' -and ($Model -or $Scenario)) {
        throw '-Model and -Scenario apply only to the run command.'
    }
    if ($AllStarts -and $Command -ne 'fit-check') {
        throw '-AllStarts applies only to fit-check.'
    }
    if ($Command -eq 'all' -and -not $DryRun) {
        & $studyPython -u run_study.py --config experiment.json --sample $Sample
    } else {
        $studyArguments = @('-u', '-m', 'orbit_propagators', $Command, '--config', 'experiment.json')
        if ($Model) { $studyArguments += @('--model', $Model) }
        if ($Sample) { $studyArguments += @('--sample', $Sample) }
        if ($Scenario) { $studyArguments += @('--scenario', $Scenario) }
        if ($DryRun) { $studyArguments += '--dry-run' }
        if ($AllStarts) { $studyArguments += '--all-starts' }
        & $studyPython @studyArguments
    }
    if ($LASTEXITCODE -ne 0) { throw "Study command failed with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
