# Credit Card Fraud Detection — Run Commands & Local URL

## Local URL
- **Local:** http://localhost:8501

*(If port `8501` is already in use, Streamlit automatically picks the next free port such as `8502` and prints it in the terminal.)*

## Run the Streamlit App (PowerShell)
```powershell
cd C:\Users\Admin\Documents\Credit
python -m streamlit run app.py
```

If multiple Python versions are installed and `python` picks the wrong one, use the explicit Python 3.14 path:
```powershell
& "C:\Program Files\Python314\python.exe" -m streamlit run app.py
```

To run on a custom port (example: `8502`):
```powershell
python -m streamlit run app.py --server.port 8502
```

To run without auto-opening a browser:
```powershell
python -m streamlit run app.py --server.headless true
```

## Stop the Server
Press `Ctrl + C` in the terminal where Streamlit is running.

## Install / Verify Dependencies
```powershell
python -m pip install -r requirements.txt
```

## Optional: Fix `'streamlit' is not recognized`
Add this folder to your Windows user **PATH** environment variable, then open a new terminal:
```text
C:\Users\Admin\AppData\Roaming\Python\Python314\Scripts
```

After that, you can run:
```powershell
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push only these files to a GitHub repository:
   - `app.py`
   - `requirements.txt`
   - `Best Credit Card Fraud Detection Model.pkl` (~56 MB)
   *(Do **not** push `creditcard.csv` — it is ~151 MB and is not required at runtime.)*
2. Open https://share.streamlit.io, connect the repository, and set the main file path to `app.py`.
3. Click **Deploy**.
