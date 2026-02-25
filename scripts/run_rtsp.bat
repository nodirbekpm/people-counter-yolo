@echo off
setlocal
cd /d %~dp0\..
python -m src.inference.rtsp_counter --camera cam1
endlocal

