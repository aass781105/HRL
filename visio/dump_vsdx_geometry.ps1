param([Parameter(Mandatory = $true)][string]$Source)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Source).Path)
try {
    $entry = $archive.GetEntry('visio/pages/page1.xml')
    $reader = [System.IO.StreamReader]::new($entry.Open())
    try { [xml]$xml = $reader.ReadToEnd() }
    finally { $reader.Dispose() }
} finally { $archive.Dispose() }

$pageSheet = $xml.SelectSingleNode("//*[local-name()='PageSheet']")
foreach ($cell in $pageSheet.SelectNodes("./*[local-name()='Cell']")) {
    if ($cell.GetAttribute('N') -in @('PageWidth','PageHeight','DrawingScale','PageScale')) {
        Write-Output ('PAGE {0}={1}' -f $cell.GetAttribute('N'),$cell.GetAttribute('V'))
    }
}
foreach ($shape in $xml.SelectNodes("//*[local-name()='Shape']")) {
    $cells = @{}
    foreach ($cell in $shape.SelectNodes("./*[local-name()='Cell']")) {
        $cells[$cell.GetAttribute('N')] = $cell.GetAttribute('V')
    }
    $textNode = $shape.SelectSingleNode("./*[local-name()='Text']")
    $label = if ($textNode) { ($textNode.InnerText -replace '\s+',' ').Trim() } else { '' }
    $label = if ($label.Length -gt 48) { $label.Substring(0,48) } else { $label }
    Write-Output ('{0,3} {1,2} X={2,7} Y={3,7} W={4,6} H={5,6} BX={6,7} BY={7,7} EX={8,7} EY={9,7} | {10}' -f $shape.GetAttribute('ID'),$shape.GetAttribute('Type'),$cells['PinX'],$cells['PinY'],$cells['Width'],$cells['Height'],$cells['BeginX'],$cells['BeginY'],$cells['EndX'],$cells['EndY'],$label)
}
