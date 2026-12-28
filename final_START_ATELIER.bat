@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Atelier TLN - Site
cd /d "%~dp0"
set "SITE=http://localhost:3100"
set "API=http://127.0.0.1:8000/api/course/status"

if not exist ".venv\Scripts\python.exe" goto not_installed
if not exist "web\node_modules" goto not_installed
if not exist "web\.next\BUILD_ID" goto not_installed
where npm >nul 2>nul
if errorlevel 1 goto no_node

rem Deja lance : on ouvre seulement la page.
curl.exe -s -f -m 5 -o nul %SITE%/api/course/status
if not errorlevel 1 (
    echo L'atelier est deja lance : %SITE%
    start "" %SITE%
    exit /b 0
)

rem L'API est prete quand elle repond. Le premier demarrage peut etre lent.
curl.exe -s -f -m 5 -o nul %API%
if not errorlevel 1 goto api_ok
start "Atelier TLN - API" cmd /k ".venv\Scripts\python.exe run_api.py"
echo [1/2] Demarrage de l'API. La premiere fois, cela peut prendre une minute ou plus.
set /a TRIES=0
:wait_api
ping -n 3 127.0.0.1 >nul
curl.exe -s -f -m 5 -o nul %API%
if not errorlevel 1 goto api_ok
set /a TRIES+=1
set /a SECONDS_=TRIES*2
echo       toujours en cours... environ %SECONDS_% s
if %TRIES% lss 90 goto wait_api
echo [ERREUR] L'API ne repond pas. Lisez le message dans l'autre fenetre.
echo          Le port 8000 est peut-etre deja utilise par un autre programme.
pause
exit /b 1

:api_ok
echo       API prete.
echo [2/2] Demarrage du site. La page s'ouvre dans quelques secondes.
echo.
echo Site : %SITE%
echo Pour arreter : Ctrl+C ici, puis fermez la fenetre de l'API.
echo.
start "" /b cmd /c "ping -n 5 127.0.0.1 >nul & start %SITE%"
call npm --prefix web start
if errorlevel 1 (
    echo [ERREUR] Le site s'est arrete. Le port 3100 est peut-etre deja utilise.
    pause
)
exit /b

:not_installed
echo [ERREUR] Le projet n'est pas encore installe.
echo          Double-cliquez d'abord sur final_INSTALLER.bat
pause
exit /b 1

:no_node
echo [ERREUR] Node.js est introuvable.
echo          Relancez final_INSTALLER.bat, ou installez Node.js : https://nodejs.org
pause
exit /b 1
