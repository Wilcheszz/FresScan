@echo off
chcp 65001 >nul
title FreshScan
cd /d "%~dp0"
echo Iniciando FreshScan... (cierra esta ventana para apagarlo)
"%~dp0venv\Scripts\python.exe" app.py
pause
