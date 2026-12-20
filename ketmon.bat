@echo off
if exist "%~dp0engine-rs\target\release\ketmon.exe" (
  "%~dp0engine-rs\target\release\ketmon.exe" %*
) else (
  node "%~dp0src\uci.js" %*
)
