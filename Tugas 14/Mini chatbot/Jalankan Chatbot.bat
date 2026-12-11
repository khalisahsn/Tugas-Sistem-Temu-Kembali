@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo.
    echo [!] Virtual environment .venv belum tersedia.
    echo     Ikuti langkah instalasi pada README.md terlebih dahulu.
    echo.
    pause
    exit /b 1
)

echo ============================================
echo   Nusa Akademika
echo   Browser akan terbuka otomatis.
echo   Tutup jendela ini untuk menghentikan chatbot.
echo ============================================
echo.

".venv\Scripts\streamlit.exe" run app.py

if errorlevel 1 (
    echo.
    echo [!] Aplikasi berhenti dengan error. Periksa pesan di atas.
    pause
)
