param([switch]$Test)
$ErrorActionPreference = 'Stop'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$compiler = Join-Path $framework 'csc.exe'
$options = @('/nologo', '/optimize+', '/codepage:65001', '/warnaserror+', '/reference:System.Security.dll',
    "/reference:$framework\System.Xaml.dll", "/reference:$framework\WPF\WindowsBase.dll",
    "/reference:$framework\WPF\PresentationCore.dll", "/reference:$framework\WPF\PresentationFramework.dll")
$source = Join-Path $PSScriptRoot 'BinanceKeySetup.cs'
if ($Test) {
    $testFile = Join-Path $PSScriptRoot '..\tests\BinanceKeySetupTest.cs'
    $testExe = Join-Path $env:TEMP ("BinanceSetupTest-" + [guid]::NewGuid().ToString('N') + ".exe")
    try {
        & $compiler @options /target:exe /main:SetupTest "/out:$testExe" $source $testFile
        if ($LASTEXITCODE -ne 0) { throw 'Test build failed' }
        & $testExe
        if ($LASTEXITCODE -ne 0) { throw 'Self-test failed' }
    } finally {
        if (Test-Path -LiteralPath $testExe) { Remove-Item -LiteralPath $testExe }
    }
}
$output = Join-Path $PSScriptRoot 'BinanceKeySetup.exe'
& $compiler @options /target:winexe "/out:$output" $source
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
Write-Output $output
