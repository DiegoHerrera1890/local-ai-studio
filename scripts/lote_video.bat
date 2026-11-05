@echo off
rem Lanza el lote de video y lo relanza si el proceso se cae o se reinicia por memoria.
rem Uso: scripts\lote_video.bat SPEC.json [--only 1,4,9] [--frames 161] [--steps 15]
rem Reanuda donde iba: los clips ya hechos se saltan.
rem   codigo 0 = todo hecho; 2 = error de configuracion (no se reintenta);
rem   3 = reinicio por memoria (reabre el modelo, hasta 40 veces);
rem   otro = caida (se reintenta hasta 8 veces).
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
set /a fallos=0
set /a reinicios=0
:loop
echo ===== %date% %time% (fallos %fallos%, reinicios por memoria %reinicios%) =====
python scripts\lote_video.py %*
set rc=%errorlevel%
if %rc%==0 goto fin
if %rc%==2 goto fin
if %rc%==3 (
  set /a reinicios+=1
  if %reinicios% geq 40 goto fin
  echo reinicio por memoria: reabriendo el modelo en 15 s...
  ping -n 16 127.0.0.1 >nul
  goto loop
)
set /a fallos+=1
if %fallos% geq 8 goto fin
echo el lote salio con codigo %rc%, relanzando en 30 s...
ping -n 31 127.0.0.1 >nul
goto loop
:fin
echo lote terminado (codigo %rc%, fallos %fallos%, reinicios por memoria %reinicios%)
