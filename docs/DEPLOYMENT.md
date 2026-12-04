# Deployment

## Docker
```bash
export EE_PROJECT=your-project-id
docker compose up --build            # http://localhost:8501
```
The `lower_shire_data` volume keeps the caches across restarts. To retrieve data without the UI:
`docker compose run --rm lower-shire python scripts/update_data.py --all`.
For Earth Engine inside the container use a service account (`EE_SERVICE_ACCOUNT_JSON`, see GEE_AUTH.md).

## Streamlit Community Cloud
1. Push the repository (without `data/cache` or secrets) to GitHub.
2. Create the app from `app.py`; Python 3.11.
3. In *App settings → Secrets* add `EE_PROJECT` and, for service-account auth, `EE_SERVICE_ACCOUNT_JSON` (see `.streamlit/secrets.toml.example`).
4. The community tier has limited memory and an ephemeral disk: caches are rebuilt after restarts, and full daily-CHIRPS or 35-year
   retrievals may exceed free limits. Prefer Docker on a small VM with a persistent volume for production use.

## Sizing
About 1 GB RAM minimum; 2 GB recommended when daily CHIRPS and MODIS are loaded. Disk: a few hundred MB for all caches over 1991–present.

## Security notes
No authentication is built in. Put the app behind your organisation's reverse proxy/SSO if it must not be public. File uploads
(station CSV) are processed in memory only. Keep service-account keys in secrets, never in the image.
