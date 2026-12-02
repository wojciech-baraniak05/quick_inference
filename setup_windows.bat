@echo off
rem Sets up the .venv virtual environment, installs requirements-dev.txt
rem (runtime packages, the notebook tooling and this package in editable mode),
rem generates the synthetic datasets and downloads the real ones.
rem Usage: setup_windows.bat [--force-download]
setlocal

cd /d "%~dp0"
set "VENV=.venv"
set "VPY=%VENV%\Scripts\python.exe"

rem --- Find a Python interpreter (py launcher first, then python on PATH)
set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY (
    where python >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python not found. Install Python 3.12+ from https://www.python.org/downloads/
    exit /b 1
)
%PY% -c "import sys; sys.exit(sys.version_info < (3, 12))"
if errorlevel 1 (
    echo [ERROR] Python 3.12+ is required ^(the pinned numpy and scipy need it^).
    exit /b 1
)

rem --- Create the virtual environment
if exist "%VPY%" (
    echo [1/4] Virtual environment %VENV% already exists.
) else (
    echo [1/4] Creating virtual environment in %VENV% ...
    %PY% -m venv "%VENV%" || goto :fail
)

rem --- Install requirements
echo [2/4] Installing requirements ...
"%VPY%" -m pip install --upgrade pip || goto :fail
"%VPY%" -m pip install -r requirements-dev.txt || goto :fail

if not exist "config.toml" (
    echo [ERROR] config.toml not found in %CD%.
    exit /b 1
)

rem --- Generate synthetic datasets
echo [3/4] Generating synthetic datasets ...
"%VPY%" -m quick_inference.datasets.generate || goto :fail

rem --- Download real datasets (the script skips the ones already downloaded)
set "FORCE="
if /i "%~1"=="--force-download" set "FORCE=--force"
echo [4/4] Downloading real datasets ^(SUSY and Year MSD are large, the first run takes a while^) ...
"%VPY%" -m quick_inference.datasets.download %FORCE% || goto :fail

echo.
echo Setup complete. Activate the environment with:  %VENV%\Scripts\activate
exit /b 0

:fail
echo.
echo [ERROR] Setup failed ^(exit code %errorlevel%^).
exit /b 1
