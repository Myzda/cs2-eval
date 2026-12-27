@echo off
title CS2 Eval
if not exist "%~dp0install.ps1" (
  echo Please unpack the ZIP first: right-click it and choose "Extract All". Then open this file again.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
if errorlevel 1 pause
