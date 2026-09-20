param([switch]$Expanded)
$ErrorActionPreference = 'Stop'
$rootPath = Split-Path -Parent $PSScriptRoot
$manuscriptStem = if ($Expanded) { 'CIIE2026_摘要與前三章_25篇文獻版' } else { 'CIIE2026_摘要與前三章' }
$docxPath = Join-Path $rootPath ($manuscriptStem + '.docx')
$pdfPath = Join-Path $PSScriptRoot ($manuscriptStem + '.pdf')
$wordApp = $null
$wordDoc = $null
try {
    Write-Output 'Creating isolated Word automation instance'
    $wordApp = New-Object -ComObject Word.Application
    Write-Output 'Opening generated manuscript'
    $wordApp.Visible = $false
    $wordApp.DisplayAlerts = 0
    $wordDoc = $wordApp.Documents.Open($docxPath, $false, $true)
    Write-Output 'Exporting PDF'
    $wordDoc.Repaginate()
    $pageCount = $wordDoc.ComputeStatistics(2)
    $wordDoc.ExportAsFixedFormat($pdfPath, 17)
    Write-Output "Pages=$pageCount"
    Write-Output "PDF=$pdfPath"
} finally {
    if ($null -ne $wordDoc) { $wordDoc.Close(0) }
    if ($null -ne $wordApp) { $wordApp.Quit() }
}
