# Public quotes only. No account access, credentials, or order API.
$ErrorActionPreference='Stop'
$dir=Join-Path $PSScriptRoot 'shadow_inputs'
$null=New-Item -ItemType Directory -Path $dir -Force
$handler=[System.Net.Http.HttpClientHandler]::new()
$handler.AllowAutoRedirect=$false
$handler.UseDefaultCredentials=$false
$handler.UseCookies=$false
$http=[System.Net.Http.HttpClient]::new($handler)
$http.Timeout=[TimeSpan]::FromSeconds(45)
$http.MaxResponseContentBufferSize=1000000
try{
    $t=[DateTimeOffset]::UtcNow
    $cut=$t.AddMinutes(-$t.Minute).AddSeconds(-$t.Second).ToUnixTimeSeconds()
    $end=$cut*1000-1
    $folder=Join-Path $dir $cut
    $null=New-Item -ItemType Directory -Path $folder -Force
    foreach($a in 'AAVE','ATOM','ETC','FIL','UNI','XLM','NEAR','VET'){
        $url='https://data-api.binance.vision/api/v3/klines?symbol='+$a+'USDT&interval=1h&limit=1000&endTime='+$end
        $dest=Join-Path $folder ($a+'.json')
        if(Test-Path -LiteralPath $dest){continue}
        $s=$http.GetStringAsync($url).GetAwaiter().GetResult()
        [IO.File]::WriteAllText($dest,$s,[Text.UTF8Encoding]::new($false))
    }
    Write-Output $cut
}finally{$http.Dispose()}

