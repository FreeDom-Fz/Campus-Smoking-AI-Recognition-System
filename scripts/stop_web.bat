@echo off
chcp 65001 >nul
echo Stopping web_app.py ...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*web_app.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Output ('killed pid ' + $_.ProcessId) }"
echo Done.
timeout /t 3 >nul