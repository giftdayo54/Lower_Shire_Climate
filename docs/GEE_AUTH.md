# Earth Engine authentication

Earth Engine supplies ERA5-Land (PET, AET, soil moisture, temperature), MODIS (NDVI/EVI/LST) and daily CHIRPS. Rainfall maps, SPI and
trends work without it.

## 1. Register a Cloud project
Go to <https://code.earthengine.google.com/register>, create or choose a Google Cloud project and register it.
Choose **noncommercial** only for research/academic use; commercial use needs a billing account and a commercial plan
(see <https://developers.google.com/earth-engine/guides/access>). Keep the **project id**.

## 2. Authenticate (interactive machine)
```bash
pip install earthengine-api          # already in requirements.txt
earthengine authenticate             # opens a browser once; credentials are stored in your home directory
export EE_PROJECT=your-project-id    # PowerShell: $env:EE_PROJECT="your-project-id"
streamlit run app.py
```

## 3. Unattended or hosted deployments (service account)
1. In the Cloud console create a **service account** in your project and a JSON key.
2. Register the service account for Earth Engine (<https://signup.earthengine.google.com/#!/service_accounts>) and grant it the *Earth Engine
   Resource Viewer* (or Writer) role.
3. Provide the key **as text** in the environment variable `EE_SERVICE_ACCOUNT_JSON` and the project in `EE_PROJECT`
   (Docker/compose environment, or Streamlit secrets). Never commit the key; `.gitignore` already excludes `secrets.toml`.

Google changes registration screens and quota rules from time to time; follow the current guide at <https://developers.google.com/earth-engine/guides/access> if a step differs.

The app never contains credentials. Connection logic: `modules/gee_connection.py`.

## Troubleshooting
* *"EE_PROJECT is not set"*: export the variable in the same shell that launches Streamlit.
* *"Earth Engine initialisation failed … not registered"*: the project is not registered for Earth Engine, or the API is not enabled.
* *Quota errors*: noncommercial tiers have monthly compute limits. Requests here are small, but retry later or reduce the year range.
* *Without Earth Engine*: only CHIRPS-based pages are available; other pages explain which dataset is missing.
