@echo off
cd /d "%~dp0"
if exist venv\Scripts\activate.bat (call venv\Scripts\activate.bat)
cd web
echo Starting PHC Bridge. Keep this window open. Close it to stop the app.
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8001"
python manage.py runserver 127.0.0.1:8001
