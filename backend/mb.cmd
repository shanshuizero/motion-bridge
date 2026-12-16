@echo off
setlocal
set "PATH=%~dp0tools;%~dp0python;%SystemRoot%\System32;%SystemRoot%"
"%~dp0python\python.exe" -I -B -X utf8 -u -m motion_bridge %*
exit /b %errorlevel%
