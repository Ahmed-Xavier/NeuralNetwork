@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   ENIMIA MetaDrive - Startup Check
echo ============================================================
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH. Please install Python 3.11.
    pause
    exit /b 1
)

python -m evo.preflight --pop-size 12
if errorlevel 1 (
    echo.
    echo Preflight check failed. Fix the missing packages above and try again.
    pause
    exit /b 1
)

:menu
echo.
echo ============================================================
echo   ENIMIA MetaDrive
echo ============================================================
echo   EVOLUTION
echo     [1] Evolve with live viewer (new run)
echo     [2] Continue last evolution run (resume latest checkpoint)
echo     [3] Evolve without viewer (headless, faster)
echo     [4] Watch the best car drive (replay best_checkpoint.npz)
echo.
echo   PPO (existing)
echo     [5] Viewer
echo     [6] Train PPO
echo     [7] Evaluate checkpoint
echo.
echo   TOOLS
echo     [8] Run all tests
echo     [9] Camera check
echo    [10] Speed test
echo.
echo     [0] Exit
echo ============================================================
set "choice="
set /p "choice=Choose [0-10]: "

if "%choice%"=="1" goto evo_live_new
if "%choice%"=="2" goto evo_live_resume
if "%choice%"=="3" goto evo_headless
if "%choice%"=="4" goto evo_replay
if "%choice%"=="5" goto ppo_viewer
if "%choice%"=="6" goto ppo_train
if "%choice%"=="7" goto ppo_eval
if "%choice%"=="8" goto run_tests
if "%choice%"=="9" goto camera_check
if "%choice%"=="10" goto speed_test
if "%choice%"=="0" goto :eof

echo Invalid choice: %choice%
goto menu

:ask_evo_params
set "POP=12"
set /p "POP=Population size [12]: "
if "%POP%"=="" set "POP=12"
set "GENS=300"
set /p "GENS=Generations (0 = until stopped) [300]: "
if "%GENS%"=="" set "GENS=300"
python -m evo.preflight --gpu-only --pop-size %POP%
exit /b 0

:make_timestamp
for /f %%t in ('python -c "import datetime; print(datetime.datetime.now().strftime('%%Y-%%m-%%d_%%H-%%M-%%S'))"') do set "RUN_TS=%%t"
exit /b 0

:evo_live_new
call :ask_evo_params
call :make_timestamp
set "RUN_DIR=%~dp0evo\runs\%RUN_TS%"
echo.
echo Starting new evolution run with live viewer...
echo   Run folder : %RUN_DIR%
echo   Press Ctrl+C to stop cleanly and shut down all workers.
echo.
python -m evo.run_live --pop-size %POP% --generations %GENS% --out-dir "%RUN_DIR%" --open-browser
echo.
echo Run saved in: %RUN_DIR%
echo   History   : %RUN_DIR%\history.csv
echo   Checkpoint: %RUN_DIR%\best_checkpoint.npz
pause
goto menu

:evo_live_resume
set "LATEST_CKPT="
for /f "delims=" %%c in ('python -m evo.find_latest evo/runs 2^>nul') do set "LATEST_CKPT=%%c"
if "%LATEST_CKPT%"=="" (
    echo [ERROR] No existing checkpoint found in evo\runs\. Start option [1] first.
    pause
    goto menu
)
for %%d in ("%LATEST_CKPT%") do set "RUN_DIR=%%~dpd"
rem Strip trailing backslash so it doesn't escape the closing quote
set "RUN_DIR=%RUN_DIR:~0,-1%"
echo.
echo Resuming from newest checkpoint:
echo   %LATEST_CKPT%
call :ask_evo_params
echo.
echo Press Ctrl+C to stop cleanly and shut down all workers.
echo.
python -m evo.run_live --resume "%LATEST_CKPT%" --pop-size %POP% --generations %GENS% --out-dir "%RUN_DIR%" --open-browser
echo.
echo Run saved in: %RUN_DIR%
echo   History   : %RUN_DIR%\history.csv
echo   Checkpoint: %RUN_DIR%\best_checkpoint.npz
pause
goto menu

:evo_headless
call :ask_evo_params
call :make_timestamp
set "RUN_DIR=%~dp0evo\runs\%RUN_TS%"
echo.
echo Starting headless evolution (no viewer)...
echo   Run folder : %RUN_DIR%
echo   Press Ctrl+C to stop cleanly and shut down all workers.
echo.
python -m evo.run_live --no-viewer --pop-size %POP% --generations %GENS% --out-dir "%RUN_DIR%"
echo.
echo Run saved in: %RUN_DIR%
echo   History   : %RUN_DIR%\history.csv
echo   Checkpoint: %RUN_DIR%\best_checkpoint.npz
pause
goto menu

:evo_replay
set "LATEST_CKPT="
for /f "delims=" %%c in ('python -m evo.find_latest evo/runs 2^>nul') do set "LATEST_CKPT=%%c"
if "%LATEST_CKPT%"=="" (
    echo [ERROR] No checkpoint found in evo\runs\. Run evolution first.
    pause
    goto menu
)
echo Replaying latest checkpoint: %LATEST_CKPT%
python -m evo.replay --checkpoint "%LATEST_CKPT%"
pause
goto menu

:ppo_viewer
python viewer\app.py
pause
goto menu

:ppo_train
python -m nn.train
pause
goto menu

:ppo_eval
set /p "checkpoint=Checkpoint path: "
python -m nn.evaluate --model "%checkpoint%"
pause
goto menu

:run_tests
echo Running evolution tests...
python -m unittest discover -s evo\tests -p "test_*.py" -v
echo.
echo Running PPO tests...
python -m unittest discover -s nn\tests -p "test_*.py"
echo.
echo Running environment test...
python tests\test_env.py
pause
goto menu

:camera_check
python -m evo.camera_check
echo.
echo Saved upscaled camera images to evo\runs\camera_check\
pause
goto menu

:speed_test
python -m evo.speed_test --workers 4 8 12 16 --steps 300 --out evo\speed_test_results.txt
pause
goto menu
