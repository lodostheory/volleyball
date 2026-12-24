@echo off
rem Registers the site's "start server" button for this Windows user (no admin). Undo: install_button.bat /remove
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_button.ps1" %1
pause
