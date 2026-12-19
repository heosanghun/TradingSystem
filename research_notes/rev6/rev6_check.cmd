@echo off
setlocal
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
"C:\Project\TradingSystem\.venv\Scripts\python.exe" -B -u "%~dp0stream.py" --pull
set "result=%errorlevel%"
if "%result%"=="0" echo Check complete. New forecasts are only written in the 08:00-08:59 KST window.
if not "%~1"=="--quiet" pause
exit /b %result%
