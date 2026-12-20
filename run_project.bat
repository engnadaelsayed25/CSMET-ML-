@echo off
setlocal
title Heart Disease Classification
cd /d "%~dp0"

echo ==========================================
echo      HEART DISEASE CLASSIFICATION
echo ==========================================

if not exist venv (
    echo [1/4] Creating Python virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Could not create venv. Make sure Python is installed and added to PATH.
        pause
        exit /b 1
    )
)

call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Could not activate virtual environment.
    pause
    exit /b 1
)

echo [2/4] Installing project requirements...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Package installation failed.
    pause
    exit /b 1
)

if not exist dataset\heart.csv (
    echo.
    echo NOTE: dataset\heart.csv was not found.
    echo Training requires the Heart Disease CSV dataset at that path,
    echo unless the training script supports downloading it automatically.
    echo.
)

echo [3/4] Training models...
python -m src.train
if errorlevel 1 (
    echo ERROR: Model training failed. Check the dataset and messages above.
    pause
    exit /b 1
)

echo [4/4] Evaluating models and starting Streamlit...
python -m src.evaluate
if errorlevel 1 (
    echo ERROR: Model evaluation failed.
    pause
    exit /b 1
)

streamlit run app.py
pause
