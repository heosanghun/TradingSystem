# Public quotes only. No account access, credentials, or order API.
$ErrorActionPreference='Stop'
$dir=Join-Path $PSScriptRoot 'observations'
$null=New-Item -ItemType Directory -Path $dir -Force
$handler=[System.Net.Http.HttpClientHandler]::new()
$handler.AllowAutoRedirect=$false
$handler.UseDefaultCredentials=$false
$handler.UseCookies=$false
$http=[System.Net.Http.HttpClient]::new($handler)
$http.Timeout=[TimeSpan]::FromSeconds(12)
$http.MaxResponseContentBufferSize=300000
try{
foreach($a in 'AAVE','ATOM','ETC','FIL','UNI','XLM','NEAR','VET'){
    $row=@{symbol=$a;start=[DateTime]::UtcNow.ToString('o')}
    foreach($kind in 'depth','trades'){
        $url='https://data-api.binance.vision/api/v3/'+$kind+'?symbol='+$a+'USDT&limit=100'
        $r=$http.GetAsync($url).GetAwaiter().GetResult()
        if(!$r.IsSuccessStatusCode){throw "public GET failed $($r.StatusCode)"}
        $row[$kind]=$r.Content.ReadAsStringAsync().GetAwaiter().GetResult()|ConvertFrom-Json -AsHashtable
        $row[$kind+'Date']=$r.Headers.Date.ToString('o')
    }
    $row.end=[DateTime]::UtcNow.ToString('o')
    $dest=Join-Path $dir ($a+'_'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'.json')
    [IO.File]::WriteAllText($dest,($row|ConvertTo-Json -Depth 9 -Compress),[Text.UTF8Encoding]::new($false))
    Write-Output ($a+' '+$row.depthDate)
}
}finally{$http.Dispose()}
