@echo off
setlocal
cd /d %~dp0\..
python -m src.training.evaluate --part all --weights runs\detect\weights\best.pt --imgsz 640 --batch 8 --device cpu
endlocal

