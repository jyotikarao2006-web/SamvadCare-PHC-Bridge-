@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo   PHC Bridge - one-time setup
echo ============================================
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or 3.12 from python.org and tick "Add python.exe to PATH".
  pause & exit /b 1
)
if not exist venv ( python -m venv venv )
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo [1/6] Core app...
pip install django requests
if errorlevel 1 ( echo CORE INSTALL FAILED - cannot continue. & pause & exit /b 1 )

echo.
echo [2/6] Speech to text (Whisper runtime)...
pip install faster-whisper
if errorlevel 1 echo   ^> speech install failed - the app still runs; see the System page.

echo.
echo [3/6] Prescription PDF (WeasyPrint; Edge/Chrome is used if this is missing)...
pip install weasyprint
if errorlevel 1 echo   ^> skipped - Edge/Chrome will make the PDFs.

echo.
echo [4/6] Translation libraries (large download, please wait)...
pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 echo   ^> torch install failed - translation will not work until this is fixed.
pip install transformers sentencepiece
if errorlevel 1 echo   ^> translation libraries failed.

echo.
echo [5/6] Voice fallback...
pip install gTTS
if errorlevel 1 echo   ^> skipped (optional).

echo.
echo [6/6] Database and doctor account...
cd web
python manage.py migrate
echo.
set /p DEMAIL=Doctor email (used to sign in): 
set /p DNAME=Doctor full name: 
python manage.py create_doctor "%DEMAIL%" --name "%DNAME%"

echo.
echo ============================================
echo  Setup finished. Next:
echo   1. Copy phc_whisper_ct2 and your .gguf file into the "models" folder.
echo   2. Install Ollama (ollama.com), then double-click setup_gemma.bat
echo   3. Double-click download_translation_model.bat (one time, about 2.5 GB)
echo   4. Double-click start.bat and open the "System" page to see what works.
echo ============================================
pause
