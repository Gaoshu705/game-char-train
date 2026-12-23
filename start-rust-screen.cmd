@echo off
setlocal
set "MODEL=%~f1"
cd /d "%~dp0"
set "APP=rust-overlay\target\release\yolo-overlay.exe"
if not exist "%APP%" (
    echo Build first in yolo-game: python scripts\rust_screen.py --build --rtx
    pause
    exit /b 1
)
if not defined MODEL if exist "runs\train\game_char_train\weights\best.pt" set "MODEL=runs\train\game_char_train\weights\best.pt"
if defined MODEL (
    "%APP%" --model "%MODEL%"
) else (
    "%APP%"
)
if errorlevel 1 (
    pause
    exit /b 1
)
