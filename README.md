This branch hosts an in silico CRISPR activity prediction tool for accessing individually trained and fine-tuned models that utilize thermodynamic features computed using NUPACK. 

# Installation guide
The installation will take ~5 min on a regular desktop.

## 1. Open the ModularCRISPRTool folder in Visual Studio Code 
## 2. Create a new virtual environment called modcrispr with Python 3.12.4
```bash
conda create --prefix ./modcrispr python=3.12.4 -y
```
## 3. Activate the modcrispr environment
```bash
conda activate ./modcrispr
```
## 4. Install the project dependencies from requirements.txt
```bash
pip install -r requirements.txt
```
## 5. Download the most updated NUPACK package (current Version 4.0.2.1) from https://www.nupack.org/, and unzip the folder in /Downloads
## 6. Install the NUPACK package
```bash
python -m pip install -U nupack -f ~/Downloads/nupack-4.0.2.1/package
```
## 7. Run the app
```bash
modcrispr/bin/python -m uvicorn fastapi_app:app --reload
```
## 8. Go to http://127.0.0.1:8000 or any suggested address on your web browser and you should be ready to use the online version of this app
