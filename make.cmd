@echo off
rem Windows without make: practice and practice-log only.
setlocal
cd /d "%~dp0"
set PYTHONPATH=src
set PY=.venv\Scripts\python.exe
if exist no-push\venv-gpu\Scripts\python.exe set PY=no-push\venv-gpu\Scripts\python.exe
set TASK=%~1
if "%~2"=="OUT" shift
set OUT=%~2
if "%TASK%"=="" goto help
if "%OUT%"=="" goto help
if "%TASK%"=="practice" goto practice
if "%TASK%"=="practice-log" goto log
:help
echo make practice FOLDER [options]    train or continue, log to FOLDER.log, then test
echo make practice-log FOLDER          follow the log from another terminal
exit /b 1
:practice
shift
shift
set REST=
:more
if "%~1"=="" goto run
set REST=%REST% %1
shift
goto more
:run
"%PY%" -m swarmflow.practicerun "%OUT%"%REST%
exit /b %ERRORLEVEL%
:log
powershell -NoProfile -Command "Get-Content -Path '%OUT%.log' -Tail 30 -Wait"
