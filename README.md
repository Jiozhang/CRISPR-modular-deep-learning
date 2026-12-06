This branch hosts an in silico CRISPR activity prediction tool that enables users to fine-tune the provided generalist model using their own datasets, with thermodynamic features computed using ViennaRNA.

# Installation guide
The installation will take ~5 min on a regular desktop.

## 1. Open the ModularCRISPRToolViennaRNA folder in Visual Studio Code 
## 2. Create a new virtual environment called modcrisprViennaRNA with Python 3.12.4
```bash
conda create --prefix ./modcrisprViennaRNA python=3.12.4 -y
```
## 3. Activate the modcrisprViennaRNA environment
```bash
conda activate ./modcrisprViennaRNA
```
## 4. Install the project dependencies from requirements.txt
```bash
pip install -r requirements.txt
```
## 5. Run the app
```bash
modcrisprViennaRNA/bin/python -m uvicorn fastapi_app:app --reload
```
## 6. Go to http://127.0.0.1:8000 or any suggested address on your web browser and you should be ready to use the online version of this app
