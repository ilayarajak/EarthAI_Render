# EarthAI 3D — Render deployment

This is a Python-only Dash application. No user-written JavaScript, React, or frontend build is required.

## 1. Add the two existing data files

Copy these files from your current EarthAI project into `assets`:

- `D:\EarthAI_Python\data\earth_texture_21600.jpg`
- `D:\EarthAI_Python\data\weather\era5_global_temperature.nc`

The expected names are:

- `assets/earth_texture_21600.jpg`
- `assets/era5_global_temperature.nc`

## 2. Test locally

Use your existing `earthai` conda environment:

```powershell
& "C:\Users\DrIlayarajaK\.conda\envs\earthai\python.exe" -m pip install -r requirements.txt
& "C:\Users\DrIlayarajaK\.conda\envs\earthai\python.exe" app.py
```

Open http://127.0.0.1:8050

## 3. Deploy on Render

1. Create a private GitHub repository named `EarthAI_Render`.
2. Upload the contents of this folder, including the two `assets` files.
3. In Render, choose **New + → Web Service** and connect that repository.
4. Select Python as the runtime. Render can use `render.yaml` settings, or enter:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:server --workers 1 --threads 4 --timeout 180`
5. Deploy. Render will provide the public `onrender.com` URL.

## Important data note

The app displays the ERA5 file copied into `assets`. It does not download fresh ERA5 data automatically. A later step can add a scheduled Python data-refresh job using your CDS credentials stored securely as Render environment variables.
