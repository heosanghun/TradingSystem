@echo off
cd /d "%~dp0"
echo Alpaca PAPER only - one session, up to one share per symbol, no short selling.
echo Use NEW paper credentials. Input is hidden. Ctrl+C stops this program.
".venv\Scripts\python.exe" -m scripts.run_alpaca_paper paper --prompt --wait
pause
