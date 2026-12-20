@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title OtoTahmin
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "models\december_cv.joblib" goto setup
if not exist "models\vehicle_v2.joblib" goto setup
echo OtoTahmin - http://127.0.0.1:8501
echo Siteyi kullanirken bu pencereyi acik tutun.
".venv\Scripts\python.exe" -c "import urllib.request as u; assert u.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=0.6).read()==b'ok'" 2>nul
if not errorlevel 1 (
    if /i not "%~1"=="--test" start "" "http://127.0.0.1:8501"
    echo Site zaten calisiyor.
    exit /b 0
)
set "headless=false"
if /i "%~1"=="--test" set "headless=true"
".venv\Scripts\python.exe" -X utf8 -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.serverAddress 127.0.0.1 --server.headless %headless%
if errorlevel 1 pause
exit /b
:setup
echo Python ortami veya model eksik. README.md dosyasindaki kurulum adimlarini kontrol edin.
pause
exit /b 1

