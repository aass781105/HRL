$ErrorActionPreference = 'Stop'

# Native Visio shapes keep every label, connector, and pictogram editable.
$pageW = 8.50
$pageH = 9.80
$outVsdx = Join-Path $PSScriptRoot 'CIIE2026_event_flow.vsdx'
$outPng = Join-Path $PSScriptRoot 'CIIE2026_event_flow.png'
$outEmf = Join-Path $PSScriptRoot 'CIIE2026_event_flow.emf'

$app = New-Object -ComObject Visio.Application
$app.Visible = $false
$doc = $null
try {
    $doc = $app.Documents.Add([string]::Empty)
    $page = $doc.Pages.Item(1)
    $page.Name = '事件流程'
    $page.PageSheet.CellsU('PageWidth').FormulaU = "$pageW in"
    $page.PageSheet.CellsU('PageHeight').FormulaU = "$pageH in"

    function Set-Style($s, [string]$fill, [string]$line, [double]$fontSize = 9.5) {
        $s.CellsU('ThemeIndex').FormulaU = '0'
        $s.CellsU('FillForegnd').FormulaU = "RGB($fill)"
        $s.CellsU('LineColor').FormulaU = "RGB($line)"
        $s.CellsU('LineWeight').FormulaU = '0.9 pt'
        $s.CellsU('Char.Font').FormulaU = 'FONT("Microsoft JhengHei")'
        $s.CellsU('Char.AsianFont').FormulaU = 'FONT("Microsoft JhengHei")'
        $s.CellsU('Char.Size').FormulaU = "$fontSize pt"
        $s.CellsU('Char.Color').FormulaU = 'RGB(38,55,68)'
        $s.CellsU('Para.HorzAlign').FormulaU = '1'
        $s.CellsU('VerticalAlign').FormulaU = '1'
    }
    function Rect([double]$cx, [double]$cy, [double]$w, [double]$h,
                  [string]$label, [string]$fill, [string]$line,
                  [double]$fontSize = 9.5, [double]$rounding = 0) {
        $s = $page.DrawRectangle($cx-$w/2, $cy-$h/2, $cx+$w/2, $cy+$h/2)
        $s.Text = $label
        Set-Style $s $fill $line $fontSize
        if ($rounding -gt 0) { $s.CellsU('Rounding').FormulaU = "$rounding in" }
        return $s
    }
    function Polygon([double[]]$points, [string]$label, [string]$fill,
                     [string]$line, [double]$fontSize = 9.5) {
        $s = $page.DrawPolyline($points, 0)
        $s.Text = $label
        Set-Style $s $fill $line $fontSize
        return $s
    }
    function Oval([double]$left,[double]$bottom,[double]$right,[double]$top,
                  [string]$fill,[string]$line) {
        $s = $page.DrawOval($left,$bottom,$right,$top)
        Set-Style $s $fill $line 1
        return $s
    }
    function Stroke([double[]]$points, [string]$color = '67,118,200',
                    [bool]$arrow = $false, [double]$weight = 1.0) {
        $s = $page.DrawPolyline($points, 0)
        $s.CellsU('ThemeIndex').FormulaU = '0'
        $s.CellsU('FillPattern').FormulaU = '0'
        $s.CellsU('LineColor').FormulaU = "RGB($color)"
        $s.CellsU('LineWeight').FormulaU = "$weight pt"
        if ($arrow) { $s.CellsU('EndArrow').FormulaU = '13' }
        return $s
    }
    function Label([double]$cx,[double]$cy,[double]$w,[double]$h,[string]$value) {
        $s = Rect $cx $cy $w $h $value '255,255,255' '255,255,255' 8.5
        $s.CellsU('LinePattern').FormulaU = '0'
        return $s
    }

    # Fix page bounds and keep arrows below the nodes.
    $bg = Rect 4.25 4.90 8.50 9.80 '' '255,255,255' '255,255,255' 1
    $bg.CellsU('LinePattern').FormulaU = '0'

    # Event cycle, including the HOLD bypass and terminal flush.
    Stroke ([double[]]@(2.025,9.00,2.225,9.00)) -arrow $true | Out-Null
    Stroke ([double[]]@(4.975,9.00,5.300,9.00)) -arrow $true | Out-Null
    Stroke ([double[]]@(6.350,8.525,6.350,8.020)) | Out-Null
    Stroke ([double[]]@(1.050,8.020,7.250,8.020)) | Out-Null
    foreach ($x in @(1.05,3.05,5.15,7.25)) {
        Stroke ([double[]]@($x,8.020,$x,7.600)) -arrow $true | Out-Null
    }
    Stroke ([double[]]@(3.050,6.800,3.050,6.450,5.150,6.450)) | Out-Null
    Stroke ([double[]]@(5.150,6.800,5.150,5.975)) -arrow $true | Out-Null
    Stroke ([double[]]@(7.250,6.800,7.250,6.450,5.150,6.450)) | Out-Null
    Stroke ([double[]]@(5.150,6.450,5.150,5.975)) -arrow $true | Out-Null
    Stroke ([double[]]@(5.150,5.225,5.150,4.700)) -arrow $true | Out-Null
    Stroke ([double[]]@(5.150,3.900,5.150,3.650,3.300,3.650,3.300,3.400)) -arrow $true | Out-Null
    Stroke ([double[]]@(1.900,7.200,2.100,7.200,2.100,3.650,3.300,3.650)) | Out-Null
    Stroke ([double[]]@(3.300,2.600,3.300,2.025)) -arrow $true | Out-Null
    Stroke ([double[]]@(4.300,1.450,5.200,1.450)) -arrow $true | Out-Null
    Stroke ([double[]]@(2.300,1.450,0.140,1.450,0.140,8.700,1.150,8.700,1.150,8.650)) -arrow $true | Out-Null

    # Main flow shapes. The three colored subprocesses intentionally convey
    # different schedule-change commitments rather than three timeline steps.
    Rect 1.15 9.00 1.75 .70 "工單到達事件`n（同時到達為同一事件）" '235,244,247' '63,103,118' 9.3 .35 | Out-Null
    Polygon ([double[]]@(2.225,8.525,4.525,8.525,4.975,9.475,2.675,9.475,2.225,8.525)) `
        "更新當前狀態`nBuffer Bₜ、鎖定 Lₜ、未來 Fₜ" '235,244,247' '63,103,118' 9.2 | Out-Null
    Rect 6.35 9.00 2.10 .95 "高層策略`n依排程狀態選擇動作" '229,236,247' '64,86,135' 9.5 | Out-Null

    Rect 1.05 7.20 1.70 .80 "暫緩釋放`nHOLD" '245,243,235' '145,125,76' 9.5 | Out-Null
    Rect 3.05 7.20 1.75 .80 '完整重排' '239,237,249' '109,92,150' 9.5 | Out-Null
    Rect 5.15 7.20 1.75 .80 '尾端追加' '235,246,239' '75,129,101' 9.5 | Out-Null
    Rect 7.25 7.20 1.75 .80 '受限插入' '250,241,232' '164,113,72' 9.5 | Out-Null
    # Subprocess side-bars.
    foreach ($x in @(2.29,3.81)) { Stroke ([double[]]@($x,6.81,$x,7.59)) '109,92,150' | Out-Null }
    foreach ($x in @(4.39,5.91)) { Stroke ([double[]]@($x,6.81,$x,7.59)) '75,129,101' | Out-Null }
    foreach ($x in @(6.49,8.01)) { Stroke ([double[]]@($x,6.81,$x,7.59)) '164,113,72' | Out-Null }

    Rect 5.15 5.60 3.40 .75 "依模式選取待排工單`n並執行對應下層排程" '239,245,244' '63,105,103' 9.5 | Out-Null
    Rect 5.15 4.30 2.70 .80 '可行性檢查與排程更新' '239,245,244' '63,105,103' 9.5 | Out-Null
    Rect 3.30 3.00 2.65 .80 '環境推進、計算回饋' '239,245,244' '63,105,103' 9.5 | Out-Null
    Polygon ([double[]]@(3.300,2.025,4.300,1.450,3.300,.875,2.300,1.450,3.300,2.025)) `
        '仍有下一到達事件？' '235,244,247' '63,103,118' 9.2 | Out-Null
    Rect 6.55 1.45 2.70 .90 "剩餘 Buffer 安全追加`n執行至完工、評估績效" '231,239,234' '70,117,85' 9.0 .40 | Out-Null

    # Miniature vector pictograms: pause, reorder, tail addition, insertion,
    # and a machine. They can be recolored/moved directly inside Visio.
    Rect .46 7.20 .08 .28 '' '145,125,76' '145,125,76' 1 | Out-Null
    Rect .62 7.20 .08 .28 '' '145,125,76' '145,125,76' 1 | Out-Null
    Stroke ([double[]]@(2.38,7.33,2.67,7.33)) '109,92,150' $false 1.4 | Out-Null
    Stroke ([double[]]@(2.38,7.20,2.59,7.20)) '109,92,150' $false 1.4 | Out-Null
    Stroke ([double[]]@(2.38,7.07,2.71,7.07)) '109,92,150' $false 1.4 | Out-Null
    Stroke ([double[]]@(2.68,7.28,2.76,7.20,2.68,7.12)) '109,92,150' | Out-Null
    Rect 4.475 7.20 .09 .14 '' '75,129,101' '75,129,101' 1 | Out-Null
    Rect 4.605 7.20 .09 .14 '' '75,129,101' '75,129,101' 1 | Out-Null
    Rect 4.855 7.20 .09 .14 '' '255,255,255' '75,129,101' 1 | Out-Null
    Stroke ([double[]]@(4.67,7.20,4.76,7.20)) '75,129,101' $true 1.2 | Out-Null
    Rect 6.575 7.20 .09 .14 '' '164,113,72' '164,113,72' 1 | Out-Null
    Rect 6.845 7.20 .09 .14 '' '164,113,72' '164,113,72' 1 | Out-Null
    Rect 6.710 7.38 .09 .12 '' '255,255,255' '164,113,72' 1 | Out-Null
    Stroke ([double[]]@(6.710,7.32,6.710,7.18)) '164,113,72' $true 1.2 | Out-Null
    Rect 4.11 4.32 .30 .16 '' '255,255,255' '63,105,103' 1 | Out-Null
    Oval 4.03 4.28 4.10 4.35 '63,105,103' '63,105,103' | Out-Null
    Stroke ([double[]]@(4.01,4.24,4.01,4.16)) '63,105,103' | Out-Null
    Stroke ([double[]]@(4.21,4.24,4.21,4.16)) '63,105,103' | Out-Null
    Stroke ([double[]]@(4.15,4.40,4.15,4.45)) '63,105,103' | Out-Null

    Label 1.90 1.65 .30 .25 '有' | Out-Null
    Label 4.50 1.65 .30 .25 '無' | Out-Null

    $doc.SaveAs($outVsdx)
    $page.Export($outPng)
    $page.Export($outEmf)
    Write-Output $outVsdx
    Write-Output $outPng
    Write-Output $outEmf
} finally {
    if ($doc) { $doc.Close() }
    $app.Quit()
}

