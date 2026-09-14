$ErrorActionPreference = "Stop"

$configPath = Join-Path $env:USERPROFILE ".codex\config.toml"
$header = "[mcp_servers.visio]"
$utf8 = [System.Text.UTF8Encoding]::new($false)
$config = [System.IO.File]::ReadAllText($configPath, $utf8)

if ($config -match "(?m)^\[mcp_servers\.visio\]\s*$") {
    Write-Output "Visio MCP is already present in $configPath"
    exit 0
}

$block = @"

[mcp_servers.visio]
command = 'C:\Users\123\.codex\tools\visio-mcp\env\python.exe'
args = ["-m", "visio_mcp"]
startup_timeout_sec = 120
tool_timeout_sec = 120
"@

if (-not $config.EndsWith("`n")) {
    $block = "`r`n$block"
}

[System.IO.File]::AppendAllText($configPath, "$block`r`n", $utf8)
Write-Output "Added Visio MCP to $configPath"
