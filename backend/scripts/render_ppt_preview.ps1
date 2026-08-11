param(
    [Parameter(Mandatory = $true)]
    [string]$PptPath,

    [Parameter(Mandatory = $true)]
    [string]$OutDir
)

$ErrorActionPreference = 'Stop'

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open($PptPath, $true, $true, $false)
    try {
        $pres.Slides.Item(1).Export((Join-Path $OutDir 'slide1.png'), 'PNG', 1600, 1200)
    } finally {
        $pres.Close()
    }
} finally {
    $app.Quit()
}

Write-Output 'rendered'
