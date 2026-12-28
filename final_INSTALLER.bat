@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Atelier TLN - Installation
cd /d "%~dp0"
set "LOG=installation.log"
set "STEP=Preparation"
set "HELP=Relancez final_INSTALLER.bat."

echo ============================================================
echo   ATELIER TLN - INSTALLATION COMPLETE
echo ============================================================
echo   Etape 1 : Python 3.12
echo   Etape 2 : Node.js
echo   Etape 3 : bibliotheques Python    (la plus longue)
echo   Etape 4 : modeles entraines et modeles de langue
echo   Etape 5 : bibliotheques du site
echo   Etape 6 : construction du site
echo.
echo   Il faut Internet et environ 5 Go libres.
echo   Ne fermez pas cette fenetre avant le message final.
echo   En cas de probleme, vous pouvez relancer ce fichier.
echo ============================================================

rem ------------------------------------------------ verifications
if not exist "requirements.lock" goto bad_folder
if not exist "web\package.json" goto bad_folder
> "%LOG%" echo %DATE% %TIME%  Debut de l'installation
if errorlevel 1 goto read_only

set "ROOT=%~dp0"
if not "%ROOT:~95,1%"=="" echo [ATTENTION] Chemin tres long. En cas d'echec, deplacez le projet dans C:\NLP-ASSIST

powershell -NoProfile -Command "if ((Get-Item -LiteralPath '.').PSDrive.Free -lt 5GB) { exit 1 }" >nul 2>nul
if errorlevel 1 echo [ATTENTION] Moins de 5 Go libres sur ce disque : l'installation peut echouer.

curl.exe -s -m 5 -o nul http://localhost:3100
if not errorlevel 1 goto running

curl.exe -s -m 20 -o nul https://pypi.org/simple/pip/
if errorlevel 1 echo [ATTENTION] Internet semble absent ou bloque : les telechargements peuvent echouer.

rem ------------------------------------------------ 1. Python
call :step "1/6" "Python 3.12"
if exist ".venv\Scripts\python.exe" goto venv_ok
echo   Recherche de Python 3.12...
call :find_python
if defined PY goto make_venv
call :ask "Python 3.12 est absent. L'installer maintenant"
if errorlevel 1 goto no_python
echo   Installation de Python 3.12...
winget install --id Python.Python.3.12 -e --source winget --accept-source-agreements --accept-package-agreements
call :find_python
if not defined PY goto no_python
:make_venv
echo   Creation de l'environnement .venv...
set "HELP=Verifiez que Python 3.12 est bien installe et que le dossier n'est pas protege."
%PY% -m venv .venv
if errorlevel 1 goto failed
:venv_ok
set "VPY=.venv\Scripts\python.exe"
set "HELP=Supprimez le dossier .venv, puis relancez final_INSTALLER.bat."
"%VPY%" -c "import sys; print('  Version :', sys.version.split()[0]); sys.exit(sys.version_info[:2] != (3, 12))"
if errorlevel 1 goto failed
call :ok

rem ------------------------------------------------ 2. Node.js
call :step "2/6" "Node.js"
call :check_node
if not errorlevel 1 goto node_ok
call :ask "Node.js 20.9 ou plus recent est absent. L'installer maintenant"
if errorlevel 1 goto no_node
echo   Installation de Node.js...
winget install --id OpenJS.NodeJS.LTS -e --source winget --accept-source-agreements --accept-package-agreements
set "PATH=%ProgramFiles%\nodejs;%PATH%"
call :check_node
if errorlevel 1 goto no_node
:node_ok
node -e "console.log('  Version : ' + process.versions.node)"
call :ok

rem ------------------------------------------------ 3. Bibliotheques Python
call :step "3/6" "Bibliotheques Python"
set "HELP=Verifiez Internet et l'espace libre. Si le message parle d'un chemin trop long, deplacez le projet dans C:\NLP-ASSIST."
"%VPY%" -m pip --version >nul 2>nul
if errorlevel 1 "%VPY%" -m ensurepip --upgrade
if errorlevel 1 goto failed
echo   [a] Telechargement et installation d'environ 120 bibliotheques.
echo       A la ligne "Installing collected packages", l'affichage reste fixe
echo       longtemps, parfois plus de 30 minutes. C'est normal : attendez.
"%VPY%" -m pip install --disable-pip-version-check --retries 5 --timeout 60 -r requirements.lock
if errorlevel 1 goto failed
echo   [b] Installation du projet et des outils de test...
"%VPY%" -m pip install --disable-pip-version-check --retries 5 --timeout 60 -e ".[dev]"
if errorlevel 1 goto failed
echo   [c] Verification de PyTorch...
"%VPY%" -c "import torch; print('  PyTorch', torch.__version__)" 2>nul
if not errorlevel 1 goto torch_ok
set "HELP=Installez Microsoft Visual C++ : https://aka.ms/vs/17/release/vc_redist.x64.exe  puis relancez final_INSTALLER.bat."
call :ask "PyTorch ne demarre pas : Microsoft Visual C++ manque sans doute. L'installer"
if errorlevel 1 goto failed
winget install --id Microsoft.VCRedist.2015+.x64 -e --source winget --accept-source-agreements --accept-package-agreements
"%VPY%" -c "import torch; print('  PyTorch', torch.__version__)"
if errorlevel 1 goto failed
:torch_ok
call :ok

rem ------------------------------------------------ 4. Modeles
call :step "4/6" "Modeles entraines et modeles de langue"
echo   Telechargement de 8 modeles (274 Mo), puis des modeles francais, anglais et arabe.
echo   Chaque fichier s'affiche quand il est termine.
set "HELP=Verifiez Internet, puis relancez : les fichiers deja telecharges sont gardes."
"%VPY%" -u scripts\setup_course.py --modeles
if errorlevel 1 goto failed
call :ok

rem ------------------------------------------------ 5. Bibliotheques du site
call :step "5/6" "Bibliotheques du site"
echo   Cette etape peut prendre quelques minutes.
set "HELP=Verifiez Internet. Fermez l'editeur ou le programme qui utilise le dossier web, puis relancez."
call npm --prefix web ci --no-audit --no-fund
if errorlevel 1 goto failed
call :ok

rem ------------------------------------------------ 6. Site
call :step "6/6" "Construction du site"
set "HELP=Lisez le message affiche au-dessus, puis relancez final_INSTALLER.bat."
call npm --prefix web run build
if errorlevel 1 goto failed
if not exist "web\.next\BUILD_ID" goto failed
call :ok

>> "%LOG%" echo %DATE% %TIME%  Installation terminee
title Atelier TLN - Installation terminee
echo.
echo ============================================================
echo   INSTALLATION TERMINEE
echo   Pour lancer le projet : double-cliquez sur final_START_ATELIER.bat
echo ============================================================
pause
exit /b 0

rem ================================================ outils
:step
set "STEP=%~1 - %~2"
title Atelier TLN - Installation %~1
echo.
echo ------------------------------------------------------------
echo [%~1] %~2     (debut : %TIME:~0,8%)
echo ------------------------------------------------------------
>> "%LOG%" echo %DATE% %TIME%  Debut  %STEP%
exit /b 0

:ok
echo   [OK] Etape %STEP%   (fin : %TIME:~0,8%)
>> "%LOG%" echo %DATE% %TIME%  OK     %STEP%
exit /b 0

:find_python
set "PY="
py -3.12 -c "" >nul 2>nul
if not errorlevel 1 set "PY=py -3.12"
if defined PY exit /b 0
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
exit /b 0

:check_node
where npm >nul 2>nul
if errorlevel 1 exit /b 1
node -e "const [a,b]=process.versions.node.split('.').map(Number); process.exit(a>20||(a===20&&b>=9)?0:1)" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0

:ask
where winget >nul 2>nul
if errorlevel 1 exit /b 1
set "ANSWER="
set /p "ANSWER=  %~1 ? (O/N) "
if /i "%ANSWER%"=="O" exit /b 0
if /i "%ANSWER%"=="Y" exit /b 0
exit /b 1

rem ================================================ erreurs
:bad_folder
echo.
echo [ERREUR] Les fichiers du projet sont introuvables.
echo          Si vous avez telecharge un ZIP, faites d'abord "Extraire tout",
echo          puis lancez final_INSTALLER.bat depuis le dossier extrait.
pause
exit /b 1

:read_only
echo.
echo [ERREUR] Impossible d'ecrire dans ce dossier.
echo          Deplacez le projet, par exemple dans Documents ou C:\NLP-ASSIST
pause
exit /b 1

:running
echo.
echo [ERREUR] Un programme utilise deja le port 3100, sans doute l'atelier.
echo          Fermez les fenetres "Atelier TLN", puis relancez final_INSTALLER.bat
pause
exit /b 1

:no_python
set "HELP=Installez Python 3.12 (64 bits) : https://www.python.org/downloads/release/python-31210/  puis relancez final_INSTALLER.bat."
goto failed

:no_node
set "HELP=Installez Node.js LTS : https://nodejs.org  puis relancez final_INSTALLER.bat."
goto failed

:failed
>> "%LOG%" echo %DATE% %TIME%  ECHEC  %STEP%
title Atelier TLN - Installation echouee
echo.
echo ============================================================
echo   [ERREUR] L'installation s'est arretee.
echo   Etape   : %STEP%
echo   Solution: %HELP%
echo.
echo   Le detail est affiche au-dessus. Historique : %LOG%
echo ============================================================
pause
exit /b 1
