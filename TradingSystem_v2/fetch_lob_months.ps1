# Optional network step. Never replace existing archives. Resume interrupted transfers.
$ErrorActionPreference = 'Stop'
$Root = Join-Path (Split-Path -Parent $PSScriptRoot) 'data\LOB'
$Rows = Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'results\lob_followup\missing_months.csv')
foreach ($Row in $Rows) {
    if ($Row.file -notmatch '^BTCUSDT-trades-20[0-9]{2}-(0[1-9]|1[0-2])\.zip$') { throw 'Unexpected filename' }
    $File = Join-Path $Root $Row.file
    $Hash = ((Get-Content -LiteralPath "$File.CHECKSUM" -Raw).Trim() -split '\s+')[0]
    if ($Hash -notmatch '^[a-f0-9]{64}$' -or $Hash -ne $Row.sha256) { throw 'Invalid digest' }
    if (Test-Path -LiteralPath $File) {
        if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Hash) { throw "Existing file failed verification $File" }
        continue
    }
    $Part = "$File.part"
    $Url = 'https://data.binance.vision/data/spot/monthly/trades/BTCUSDT/' + $Row.file
    if (-not (Test-Path -LiteralPath $Part) -or (Get-FileHash -LiteralPath $Part -Algorithm SHA256).Hash -ne $Hash) {
        & curl.exe --fail --silent --show-error --location --proto '=https' --connect-timeout 15 --retry 2 --continue-at - --output $Part $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed $Url" }
    }
    if ((Get-FileHash -LiteralPath $Part -Algorithm SHA256).Hash -ne $Hash) { throw "Invalid archive $Part" }
    Rename-Item -LiteralPath $Part -NewName $Row.file
    Write-Output "Verified $File"
}

