# Download only the published archive and digest using the OS HTTPS client.
# No external process, credentials, redirects, machine logs, or data uploads.
$ErrorActionPreference='Stop'
$dir=Join-Path $PSScriptRoot 'minute_check'
$null=New-Item -ItemType Directory -Path $dir -Force
$handler=[System.Net.Http.HttpClientHandler]::new()
$handler.AllowAutoRedirect=$false
$handler.UseDefaultCredentials=$false
$handler.UseCookies=$false
$http=[System.Net.Http.HttpClient]::new($handler)
$http.Timeout=[TimeSpan]::FromSeconds(35)
$http.MaxResponseContentBufferSize=10000000
$hash=[System.Security.Cryptography.SHA256]::Create()
try{
$required=Import-Csv -LiteralPath (Join-Path $PSScriptRoot "minute_required.csv")
foreach($n in 0..34){
    $m=([datetime]'2024-01-01').AddMonths($n).ToString('yyyy-MM')
    $todo=@()
    foreach($sym in 'AAVE','ATOM','ETC','FIL','UNI','XLM','NEAR','VET'){
        if($sym -notin ($required|Where-Object {$_.month -eq $m}).symbol){continue}
        $file=$sym+'USDT-1m-'+$m+'.zip'
        $dest=Join-Path $dir $file
        $receipt=[IO.Path]::ChangeExtension($dest,'json')
        if(Test-Path -LiteralPath $receipt){continue}
        $url='https://data.binance.vision/data/spot/monthly/klines/'+$sym+'USDT/1m/'+$file
        $todo+=[pscustomobject]@{File=$file;Path=$dest;Receipt=$receipt;Url=$url;Check=$http.GetStringAsync($url+'.CHECKSUM');Bytes=$http.GetByteArrayAsync($url)}
    }
    foreach($job in $todo){
        $digest=$job.Check.GetAwaiter().GetResult().Trim().Split(' ')[0].ToLowerInvariant()
        $bytes=$job.Bytes.GetAwaiter().GetResult()
        $verified=[BitConverter]::ToString($hash.ComputeHash($bytes)).Replace('-','').ToLowerInvariant()
        if($verified -cne $digest){throw 'SHA-256 mismatch'}
        if(!(Test-Path -LiteralPath $job.Path)){[IO.File]::WriteAllBytes($job.Path,$bytes)}
        if((Get-FileHash -LiteralPath $job.Path -Algorithm SHA256).Hash -ne $digest){throw 'stored hash mismatch'}
        $meta=@{url=$job.Url;sha256=$digest;collected=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json -Compress
        [IO.File]::WriteAllText($job.Receipt,$meta,[Text.UTF8Encoding]::new($false))
    }
    Write-Output ($m+' verified')
}
}finally{$hash.Dispose();$http.Dispose()}

