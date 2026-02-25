@echo off
setlocal
cd /d %~dp0\..
python -m src.training.train --part all --epochs 100 --batch 8 --imgsz 640 --device cpu
endlocal

