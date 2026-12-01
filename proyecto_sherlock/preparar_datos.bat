@echo off
rem ---------------------------------------------------------------------------------------------
rem Prepara las carpetas FIJAS que usan los programas de Sherlock (iguales en todos los PCs):
rem     C:\sherlock_oil\images_color   imagenes de validacion (20)
rem     C:\sherlock_oil\detections_ai  aqui guarda Sherlock las detecciones
rem     C:\astrocyte_oil\models        modelo oil_detect_v1.mod
rem Hay que ejecutarlo UNA vez por PC. No necesita Python.
rem (Sherlock no resuelve rutas relativas desde la carpeta del programa y no abre rutas con tildes.)
rem ---------------------------------------------------------------------------------------------
setlocal
set "AQUI=%~dp0"
set "DATOS=C:\sherlock_oil"
set "MODELO=C:\astrocyte_oil\models"

mkdir "%DATOS%\images_color" 2>nul
mkdir "%DATOS%\detections_ai" 2>nul
mkdir "%MODELO%" 2>nul

if exist "%AQUI%datos_val\images_color\*.bmp" (
    echo Copiando imagenes BMP a %DATOS%\images_color ...
    xcopy /Y /Q "%AQUI%datos_val\images_color\*.bmp" "%DATOS%\images_color\"
) else (
    echo No hay BMP; copiando los JPG originales a %DATOS%\images_color ...
    xcopy /Y /Q "%AQUI%datos_val\images\*.jpg" "%DATOS%\images_color\"
)

if exist "%MODELO%\oil_detect_v1.mod" (
    echo El modelo ya esta en %MODELO%
) else if exist "%AQUI%modelo\oil_detect_v1.mod" (
    echo Copiando el modelo a %MODELO% ...
    xcopy /Y /Q "%AQUI%modelo\oil_detect_v1.mod" "%MODELO%\"
) else (
    echo AVISO: falta el modelo. Descargalo con:  py -3.12 proyecto_sherlock\drive_model.py download
)

rem Borra resultados de ejecuciones anteriores para empezar una medicion limpia
del /Q "%DATOS%\detections_ai\*.txt" "%DATOS%\times_ai.txt" 2>nul

echo.
echo Listo. Abre sherlock_ai.sh8 en Sherlock y pulsa Run once (una vez por imagen).
pause
