@echo off
rem Starts the TEG-COR dashboard and opens it in your browser.
rem Close this window to stop the dashboard.
title TEG-COR dashboard - close this window to stop it
cd /d "%~dp0"
set URL=http://localhost:8501

rem Already running? Then just open it.
netstat -ano | findstr /r /c:"127.0.0.1:8501 .*LISTENING" /c:"\[::1\]:8501 .*LISTENING" >nul
if %errorlevel%==0 (
    start "" %URL%
    exit /b 0
)

echo Starting the TEG-COR dashboard. Your browser opens as soon as it is ready
echo (usually 5-15 seconds). If it does not, open %URL% yourself.
echo.
echo Keep this window open while you use the dashboard; close it to stop.
echo.

rem In the background: wait until the server answers, then open the browser (gives up after 2 minutes).
start "" /b powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "for ($i = 0; $i -lt 120; $i++) { if ((curl.exe -s -m 2 %URL%/_stcore/health) -eq 'ok') { Start-Process '%URL%'; break }; Start-Sleep -Seconds 1 }"

rem Headless: Streamlit itself never prompts or opens a browser; the line above does that.
".venv\Scripts\python.exe" -m streamlit run src\dashboard\app.py --server.port 8501 --server.headless true
echo.
echo The dashboard stopped. See the messages above.
pause
