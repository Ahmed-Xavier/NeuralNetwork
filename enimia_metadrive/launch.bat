@echo off
setlocal
cd /d "%~dp0"
echo ENIMIA MetaDrive
echo [1] Viewer
echo [2] Run tests
echo [3] Train PPO
echo [4] Evaluate checkpoint
set /p choice=Choose: 
if "%choice%"=="1" python viewer\app.py
if "%choice%"=="2" (
  python -m unittest discover -s nn\tests -p "test_*.py"
  python tests\test_env.py
  pause
)
if "%choice%"=="3" python -m nn.train
if "%choice%"=="4" goto eval_checkpoint
goto :eof
:eval_checkpoint
set /p checkpoint=Checkpoint path: 
python -m nn.evaluate --model "%checkpoint%"
pause
