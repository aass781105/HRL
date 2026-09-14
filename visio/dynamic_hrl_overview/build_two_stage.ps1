$ErrorActionPreference = 'Stop'

$pageWidth = 12.0
$pageHeight = 11.2
$app = New-Object -ComObject Visio.Application
$doc = $app.Documents.Add([string]::Empty)
$page = $doc.Pages.Item(1)
$page.Name = 'Two-stage HRL flow'
$page.PageSheet.CellsU('PageWidth').FormulaU = "$pageWidth in"
$page.PageSheet.CellsU('PageHeight').FormulaU = "$pageHeight in"

# Keep exported images from cropping directly against the outer feedback loops.
$background = $page.DrawRectangle(0, 0, $pageWidth, $pageHeight)
$background.CellsU('ThemeIndex').FormulaU = '0'
$background.CellsU('FillForegnd').FormulaU = 'RGB(255,255,255)'
$background.CellsU('LinePattern').FormulaU = '0'
$background.CellsU('Char.Size').FormulaU = '1 pt'

function Style-Shape($shape, $fill, $line, $size = 14, $bold = 0) {
    $shape.CellsU('ThemeIndex').FormulaU = '0'
    $shape.CellsU('FillForegnd').FormulaU = "RGB($fill)"
    $shape.CellsU('LineColor').FormulaU = "RGB($line)"
    $shape.CellsU('LineWeight').FormulaU = '1.25 pt'
    $shape.CellsU('Char.Font').FormulaU = 'GUARD(FONT("Segoe UI"))'
    $shape.CellsU('Char.AsianFont').FormulaU = 'GUARD(FONT("Segoe UI"))'
    $shape.CellsU('Char.Size').FormulaU = "$size pt"
    $shape.CellsU('Char.Style').FormulaU = "$bold"
    $shape.CellsU('Char.Color').FormulaU = 'RGB(28,42,56)'
    $shape.CellsU('Para.HorzAlign').FormulaU = '1'
    $shape.CellsU('VerticalAlign').FormulaU = '1'
}

function Box($x, $y, $w, $h, $text, $fill, $size = 14, $bold = 0) {
    $shape = $page.DrawRectangle($x, ($pageHeight-$y-$h), ($x+$w), ($pageHeight-$y))
    $shape.Text = $text
    Style-Shape $shape $fill '54,65,77' $size $bold
    $shape.CellsU('Rounding').FormulaU = '0.09 in'
    return $shape
}

function Diamond($cx, $y, $w, $h, $text, $fill, $line, $size = 14) {
    $half = $w / 2.0
    $midY = $y + ($h / 2.0)
    $bottom = $y + $h
    $points = [double[]]@(
        $cx, ($pageHeight-$y),
        ($cx+$half), ($pageHeight-$midY),
        $cx, ($pageHeight-$bottom),
        ($cx-$half), ($pageHeight-$midY),
        $cx, ($pageHeight-$y)
    )
    $shape = $page.DrawPolyline($points, 0)
    $shape.Text = $text
    Style-Shape $shape $fill $line $size 1
    return $shape
}

function Terminator($x, $y, $w, $h, $text, $fill, $size = 14) {
    $shape = $page.DrawOval($x, ($pageHeight-$y-$h), ($x+$w), ($pageHeight-$y))
    $shape.Text = $text
    Style-Shape $shape $fill '54,65,77' $size 1
    return $shape
}

function Label($x, $y, $w, $h, $text, $size = 11, $bold = 0, $color = '28,42,56') {
    $shape = Box $x $y $w $h $text '255,255,255' $size $bold
    $shape.CellsU('LinePattern').FormulaU = '0'
    $shape.CellsU('FillPattern').FormulaU = '0'
    $shape.CellsU('Char.Color').FormulaU = "RGB($color)"
    return $shape
}

function Arrow($points, $color = '54,65,77', $dash = 0) {
    for ($i = 0; $i -lt $points.Count - 1; $i++) {
        $start = $points[$i]
        $finish = $points[$i+1]
        $line = $page.DrawLine(
            $start[0], ($pageHeight-$start[1]),
            $finish[0], ($pageHeight-$finish[1])
        )
        $line.CellsU('ThemeIndex').FormulaU = '0'
        $line.CellsU('LineColor').FormulaU = "RGB($color)"
        $line.CellsU('LineWeight').FormulaU = '1.45 pt'
        if ($dash) {
            $line.CellsU('LinePattern').FormulaU = '2'
        }
        if ($i -eq $points.Count - 2) {
            $line.CellsU('EndArrow').FormulaU = '13'
        }
    }
}

Label 0.4 0.12 11.2 0.45 'Dynamic FJSP scheduling workflow' 21 1
$start = Terminator 5.05 0.75 1.9 0.52 'START' '232,238,243' 14
$arrival = Box 4.05 1.55 3.9 0.72 "New jobs arrive`nUpdate job buffer" '238,242,245' 14 0
$release = Diamond 6.0 2.65 3.7 1.25 "High-level PPO`nRelease jobs now?" '221,235,247' '56,99,145' 15
$strategy = Diamond 6.0 4.25 3.7 1.30 "High-level PPO`nSelect scheduling method" '221,235,247' '56,99,145' 14

$full = Box 0.70 6.00 2.80 0.85 "Full rescheduling`nPPO" '224,239,225' 13 1
$append = Box 4.60 6.00 2.80 0.85 "Continue / append`nPPO" '224,239,225' 13 1
$greedy = Box 8.50 6.00 2.80 0.85 "Greedy insertion" '224,239,225' 13 1
$schedule = Box 4.05 7.35 3.90 0.65 'Generate / update schedule' '238,242,245' 13 0
$advance = Box 4.05 8.25 3.90 0.68 "Advance simulation clock`nUpdate shop state" '249,240,219' 13 0
$done = Diamond 6.0 9.20 3.10 1.05 "Simulation`nfinished?" '249,240,219' '154,119,52' 14
$end = Terminator 5.10 10.55 1.80 0.48 'END' '232,238,243' 14

Arrow @(@(6.0,1.27), @(6.0,1.55))
Arrow @(@(6.0,2.27), @(6.0,2.65))
Arrow @(@(6.0,3.90), @(6.0,4.25)) '56,99,145'
Label 6.08 3.90 0.80 0.28 'Yes' 11 1 '56,99,145'

Arrow @(@(7.85,3.275), @(11.65,3.275), @(11.65,8.59), @(7.95,8.59)) '154,119,52'
Label 8.00 2.93 1.35 0.30 'No / HOLD' 11 1 '154,119,52'

Arrow @(@(4.15,4.90), @(2.10,4.90), @(2.10,6.00)) '56,99,145'
Arrow @(@(6.00,5.55), @(6.00,6.00)) '56,99,145'
Arrow @(@(7.85,4.90), @(9.90,4.90), @(9.90,6.00)) '56,99,145'

Arrow @(@(2.10,6.85), @(2.10,7.15), @(6.00,7.15), @(6.00,7.35))
Arrow @(@(6.00,6.85), @(6.00,7.35))
Arrow @(@(9.90,6.85), @(9.90,7.15), @(6.00,7.15), @(6.00,7.35))
Arrow @(@(6.00,8.00), @(6.00,8.25))
Arrow @(@(6.00,8.93), @(6.00,9.20))
Arrow @(@(6.00,10.25), @(6.00,10.55))
Label 6.10 10.25 0.75 0.25 'Yes' 11 1 '154,119,52'

Arrow @(@(4.45,9.725), @(0.35,9.725), @(0.35,1.91), @(4.05,1.91)) '56,99,145'
Label 3.55 9.37 0.75 0.25 'No' 11 1 '56,99,145'
Label 0.48 8.65 2.55 0.55 "Next event`nState / reward feedback" 11 0 '56,99,145'

$out = Join-Path $PSScriptRoot 'dynamic_hrl_two_stage_flow.vsdx'
$doc.SaveAs($out)
$page.Export((Join-Path $PSScriptRoot 'dynamic_hrl_two_stage_flow.png'))
$page.Export((Join-Path $PSScriptRoot 'dynamic_hrl_two_stage_flow.emf'))
$doc.Close()
$app.Quit()
Write-Output $out
