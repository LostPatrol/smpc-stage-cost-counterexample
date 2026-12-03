# Compile the official-class manuscript and its standalone proof supplement.
[CmdletBinding()]
param([string]$BuildDirectory)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $BuildDirectory) {
    $projectAgent = Join-Path $projectRoot 'agent'
    $BuildDirectory = if (Test-Path -LiteralPath $projectAgent) {
        Join-Path $projectAgent 'codex\automatica-round2\latex'
    } else {
        Join-Path $PSScriptRoot '.build'
    }
}
New-Item -ItemType Directory -Path $BuildDirectory -Force | Out-Null
$BuildDirectory = (Resolve-Path -LiteralPath $BuildDirectory).Path
$pdfLaTex = (Get-Command pdflatex -CommandType Application).Source
$bibtex = (Get-Command bibtex -CommandType Application).Source

# Record each TeX invocation and expose the final diagnostic if it fails.
function Invoke-TexPass {
    param([string]$Program, [string[]]$Options, [string]$Log)
    & $Program @Options > $Log
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $Log -Tail 35
        throw "$Program failed with exit code $LASTEXITCODE. Full output is in $Log."
    }
}

foreach ($source in 'autart.cls','manuscript.tex','proof-supplement.tex','references.bib') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $source) -Destination $BuildDirectory -Force
}
$documents = @('manuscript', 'proof-supplement')
Push-Location -LiteralPath $BuildDirectory
try {
    foreach ($name in $documents) {
        $texOptions = @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', "$name.tex")
        Invoke-TexPass -Program $pdfLaTex -Options $texOptions -Log "$name-pass1.txt"
        Invoke-TexPass -Program $bibtex -Options @($name) -Log "$name-bibtex.txt"
        # Allow the table of contents and page references to settle after BibTeX.
        $rerun = 'undefined references|undefined citations|Rerun to get cross-references'
        for ($pass = 2; $pass -le 5; $pass++) {
            Invoke-TexPass -Program $pdfLaTex -Options $texOptions -Log "$name-pass$pass.txt"
            if ($pass -ge 3 -and -not (Select-String -LiteralPath "$name.log" -Pattern $rerun -Quiet)) {
                break
            }
        }
        if (Select-String -LiteralPath "$name.log" -Pattern $rerun -Quiet) {
            throw "Unresolved references in $name.log."
        }
    }
    foreach ($name in $documents) {
        Copy-Item -LiteralPath "$name.pdf" -Destination $PSScriptRoot -Force
        Write-Output "Built $name.pdf"
    }
} finally {
    Pop-Location
}
