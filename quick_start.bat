@echo off
echo MCNN Crowd Counting - Quick Setup
echo ====================================

echo Step 1: Preparing data structure...
"C:/Users/Digvijay/Desktop/CROWD DENSITY/.venv/Scripts/python.exe" prepare_data.py

echo.
echo Step 2: Testing implementation...
"C:/Users/Digvijay/Desktop/CROWD DENSITY/.venv/Scripts/python.exe" test_mcnn.py

echo.
echo Step 3: Ready to train!
echo To start training, run:
echo "C:/Users/Digvijay/Desktop/CROWD DENSITY/.venv/Scripts/python.exe" index.py --data_root ./data --batch_size 4 --epochs 20

pause
