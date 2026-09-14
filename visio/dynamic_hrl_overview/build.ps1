$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject Visio.Application
$doc = $app.Documents.Add([string]::Empty)
$page = $doc.Pages.Item(1)
$page.Name = 'Research overview'
$page.PageSheet.CellsU('PageWidth').FormulaU = '12 in'
$page.PageSheet.CellsU('PageHeight').FormulaU = '8.5 in'
function Box($x,$y,$w,$h,$text,$fill,$size=14,$bold=0) {
    $s = $page.DrawRectangle($x, (8.5-$y-$h), ($x+$w), (8.5-$y))
    $s.Text = $text
    $s.CellsU('ThemeIndex').FormulaU = '0'
    $s.CellsU('FillForegnd').FormulaU = "RGB($fill)"
    $s.CellsU('LineColor').FormulaU = 'RGB(54,65,77)'
    $s.CellsU('LineWeight').FormulaU = '1.2 pt'
    $s.CellsU('Rounding').FormulaU = '0.09 in'
    $s.CellsU('Char.Font').FormulaU = 'GUARD(FONT("Segoe UI"))'
    $s.CellsU('Char.AsianFont').FormulaU = 'GUARD(FONT("Segoe UI"))'
    $s.CellsU('Char.Size').FormulaU = "$size pt"
    $s.CellsU('Char.Style').FormulaU = "$bold"
    $s.CellsU('Char.Color').FormulaU = 'RGB(30,43,57)'
    $s.CellsU('Para.HorzAlign').FormulaU = '1'
    $s.CellsU('VerticalAlign').FormulaU = '1'
    return $s
}
function Label($x,$y,$w,$h,$text,$size=12,$bold=0) {
    $s = Box $x $y $w $h $text '255,255,255' $size $bold
    $s.CellsU('LinePattern').FormulaU = '0'
    $s.CellsU('FillPattern').FormulaU = '0'
}
function Arrow($points,$color='54,65,77',$dash=0) {
    for($i=0;$i -lt $points.Count-1;$i++) {
        $a=$points[$i]; $b=$points[$i+1]
        $s=$page.DrawLine($a[0],(8.5-$a[1]),$b[0],(8.5-$b[1]))
        $s.CellsU('LineColor').FormulaU="RGB($color)"
        $s.CellsU('LineWeight').FormulaU='1.4 pt'
        if($dash){$s.CellsU('LinePattern').FormulaU='2'}
        if($i -eq $points.Count-2){$s.CellsU('EndArrow').FormulaU='13'}
    }
}
Label 0.3 0.1 11.4 0.45 'Dynamic FJSP: hierarchical scheduling' 21 1
$initial=Box 4.2 0.75 3.6 0.55 'Create initial schedule' '238,242,245' 14
$arrival=Box 4.2 1.65 3.6 0.65 "New jobs arrive`nAdd to buffer" '238,242,245' 14
$diamond=$page.DrawPolyline([double[]]@(6,5.85,7.8,5.25,6,4.65,4.2,5.25,6,5.85),0)
$diamond.CellsU('ThemeIndex').FormulaU='0'
$diamond.CellsU('FillForegnd').FormulaU='RGB(222,234,247)'
$diamond.CellsU('LineColor').FormulaU='RGB(56,99,145)'
$diamond.CellsU('LineWeight').FormulaU='1.2 pt'
Label 4.7 2.85 2.6 0.8 "High-level PPO`nSelect action" 15 1
$hold=Box 9.1 2.925 2.4 0.65 "HOLD`nKeep jobs in buffer" '249,240,219' 13
$full=Box 1.7 4.35 2.6 0.85 "Full rescheduling`nLL PPO" '224,239,225' 14 1
$append=Box 4.7 4.35 2.6 0.85 "Continue / append`nLL PPO" '224,239,225' 14 1
$insert=Box 7.7 4.35 2.6 0.85 "Urgent insertion`nGreedy insertion" '224,239,225' 14 1
$update=Box 4.2 5.65 3.6 0.6 'Update schedule and shop state' '238,242,245' 13
Arrow @(@(6,1.3),@(6,1.65))
Arrow @(@(6,2.3),@(6,2.65))
Arrow @(@(6,3.85),@(6,4.35)) '56,99,145'
Arrow @(@(4.2,3.25),@(3,3.25),@(3,4.35)) '56,99,145'
Arrow @(@(6.9,3.55),@(9,3.55),@(9,4.35)) '56,99,145'
Arrow @(@(7.8,3.25),@(9.1,3.25)) '154,119,52'
Arrow @(@(3,5.2),@(3,5.45),@(6,5.45),@(6,5.65))
Arrow @(@(6,5.2),@(6,5.65))
Arrow @(@(9,5.2),@(9,5.45),@(6,5.45),@(6,5.65))
Arrow @(@(10.3,3.575),@(11.65,3.575),@(11.65,5.95),@(7.8,5.95)) '154,119,52'
$done=$page.DrawPolyline([double[]]@(6,1.95,7.5,1.45,6,0.95,4.5,1.45,6,1.95),0)
$done.CellsU('ThemeIndex').FormulaU='0'
$done.CellsU('FillForegnd').FormulaU='RGB(249,240,219)'
$done.CellsU('LineColor').FormulaU='RGB(154,119,52)'
Label 4.8 6.72 2.4 0.65 "Simulation`nfinished?" 14 1
Arrow @(@(6,6.25),@(6,6.55))
$end=Box 5.25 7.9 1.5 0.4 'END' '238,242,245' 14 1
Arrow @(@(6,7.55),@(6,7.9))
Label 6.1 7.57 0.7 0.28 'Yes' 11
Arrow @(@(4.5,7.05),@(0.9,7.05),@(0.9,1.975),@(4.2,1.975)) '56,99,145'
Label 3.45 6.68 0.7 0.28 'No' 11
Label 0.95 6.1 2.7 0.5 "State / reward`nNext job arrival" 11
$out = Join-Path $PSScriptRoot 'dynamic_hrl_overview.vsdx'
$doc.SaveAs($out)
$page.Export((Join-Path $PSScriptRoot 'dynamic_hrl_overview.png'))
$page.Export((Join-Path $PSScriptRoot 'dynamic_hrl_overview.emf'))
$doc.Close()
$app.Quit()
Write-Output $out
