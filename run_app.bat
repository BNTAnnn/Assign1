@echo off
cd /d "%~dp0"
echo ======================================================================
echo          Vietnam Housing Price Prediction - Web App Launcher
echo ======================================================================
echo.

:: 1. Check for Virtual Environment
if not exist .venv (
    echo [ERROR] Virtual environment .venv was not found in this folder.
    echo Please make sure you are running this script from the workspace directory.
    pause
    exit /b 1
)

:: 2. Activate Virtual Environment and install dependencies
echo [1/4] Activating virtual environment and installing dependencies...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn flask
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)
echo.

:: 3. Train and Save the model
echo [2/4] Training the Random Forest model and extracting metadata...
python train_and_save.py
if not exist model_data.pkl.gz (
    echo [ERROR] Model training failed, model_data.pkl.gz was not created.
    pause
    exit /b 1
)
echo.

:: 4. Start the Web Server in the background
echo [3/4] Starting the Flask backend web server...
start /b python api/index.py
echo Server started in background.
echo.

:: 5. Open in Web Browser
echo [4/4] Opening the web application in your browser...
timeout /t 3 /nobreak >nul
start http://127.0.0.1:5000
echo.
echo ======================================================================
echo  Application is running at: http://127.0.0.1:5000
echo  To shut down the server, close this command prompt window.
echo ======================================================================
pause
