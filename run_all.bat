@echo off
REM Full pipeline. Run from the project folder with the virtual environment activated.
python prepare_data.py || exit /b 1
python train.py || exit /b 1
python analyze.py || exit /b 1
echo Done. See the out folder.
