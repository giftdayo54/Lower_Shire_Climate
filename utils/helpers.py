import streamlit as st
from utils.helpers_prov import PROVENANCE
import config
from utils.geospatial import load_districts, region_bounds, district_masks
from modules.data_acquisition import load_stack


@st.cache_data(show_spinner="Loading district boundaries…")
def get_districts():
    return load_districts()


@st.cache_resource(show_spinner="Loading cached CHIRPS…")
def get_chirps(_version: int = 0):
    """_version = number of cached files; changes cache key when new months are downloaded."""
    gdf = get_districts()
    da = load_stack("monthly")
    from affine import Affine
    tr = Affine(*da.attrs["transform"])
    masks = district_masks(gdf, tr, (da.sizes["y"], da.sizes["x"]))
    return da, masks


def cache_count() -> int:
    d = config.CACHE_DIR / "chirps_monthly"
    return len(list(d.glob("*.tif"))) if d.exists() else 0




def provenance_panel(keys):
    with st.expander("Data sources and limitations"):
        for k in keys:
            p = PROVENANCE[k]
            st.markdown(f"**{k}**  \nSource: {p['source']}  \nResolution: {p['resolution']}  \n"
                        f"Units: {p['units']}  \nCoverage: {p['coverage']}  \nLimitations: {p['limitations']}")


def era5_cache_count() -> int:
    d = config.ERA5_CACHE
    return len(list(d.glob("*.npz"))) if d.exists() else 0


@st.cache_resource(show_spinner="Loading ERA5-Land…")
def get_era5(var: str, _version: int = 0):
    from modules.evapotranspiration import load_era5
    return load_era5(var)




def _count(d, pat="*.npz"):
    return len(list(d.glob(pat))) if d.exists() else 0


def veg_cache_count() -> int: return _count(config.VEG_CACHE)
def soil_cache_count() -> int: return _count(config.SOIL_CACHE)


@st.cache_resource(show_spinner="Loading MODIS…")
def get_modis(var: str, _version: int = 0):
    from modules.vegetation_analysis import load_modis
    return load_modis(var, get_chirps(cache_count())[0])


@st.cache_resource(show_spinner="Loading soil moisture…")
def get_soil(var: str, _version: int = 0):
    from modules.soil_moisture import load_soil
    return load_soil(var, get_chirps(cache_count())[0])




def daily_cache_count() -> int: return _count(config.DAILY_CACHE)
def t2m_cache_count() -> int: return _count(config.T2M_CACHE)


@st.cache_resource(show_spinner="Loading daily CHIRPS…")
def get_daily(_version: int = 0):
    from modules.rainfall_extremes import load_daily
    return load_daily(get_chirps(cache_count())[0])


@st.cache_resource(show_spinner="Loading 2 m temperature…")
def get_t2m(_version: int = 0):
    from modules.era5_land import load_var
    return load_var(config.T2M_CACHE, "t2m", get_chirps(cache_count())[0], convert=lambda a: a - 273.15,
                    units="degC", source="ERA5-Land temperature_2m (via Earth Engine)")




def imerg_cache_count() -> int:
    return _count(config.IMERG_MONTHLY_CACHE)


def imerg_daily_count() -> int:
    return _count(config.IMERG_DAILY_CACHE)


@st.cache_resource(show_spinner="Loading IMERG monthly…")
def get_imerg_monthly(_version: int = 0):
    from modules.imerg import load_monthly
    return load_monthly(get_chirps(cache_count())[0])


@st.cache_resource(show_spinner="Loading IMERG daily…")
def get_imerg_daily(_version: int = 0):
    from modules.imerg import load_daily
    return load_daily(get_chirps(cache_count())[0])


def wapor_cache_count(ver: str) -> int:
    return _count(config.WAPOR_CACHE[ver])


def wapor_versions() -> list[str]:
    return [v for v in ("v3", "v2") if wapor_cache_count(v)]


@st.cache_resource(show_spinner="Loading WaPOR…")
def get_wapor(var: str, ver: str, _version: int = 0):
    from modules.wapor import load_wapor
    return load_wapor(var, ver, get_chirps(cache_count())[0])


def era5_precip_count() -> int:
    return _count(config.ERA5_PRECIP_CACHE)


@st.cache_resource(show_spinner="Loading ERA5-Land precipitation…")
def get_era5_precip(_version: int = 0):
    from modules.era5_precip import load_precip
    return load_precip(get_chirps(cache_count())[0])


def counts():
    return (cache_count(), era5_cache_count(), soil_cache_count(), t2m_cache_count(), veg_cache_count(), imerg_cache_count(), _count(config.SMAP_CACHE), wapor_cache_count("v3") + wapor_cache_count("v2"), era5_precip_count())


@st.cache_resource(show_spinner="Preparing datasets…")
def layer_ctx(nc, ne, ns, nt, nv, ni=0, nsm=0, nw=0, nep=0):
    da, _ = get_chirps(nc)
    ctx = {"P": da}
    if ne:
        from modules.evapotranspiration import regrid_to
        ctx["pet"], ctx["aet"] = regrid_to(get_era5("pet", ne), da), regrid_to(get_era5("aet", ne), da)
    if ns: ctx["sm"] = get_soil("sm3", ns)
    if nt: ctx["t2m"] = get_t2m(nt)
    if nv: ctx["ndvi"], ctx["evi"], ctx["lst"] = get_modis("ndvi", nv), get_modis("evi", nv), get_modis("lst", nv)
    if ni: ctx["imerg"] = get_imerg_monthly(ni)
    if nep: ctx["era5p"] = get_era5_precip(nep)
    if nsm: ctx["smap_root"], ctx["smap_surf"] = get_smap("root", nsm), get_smap("surf", nsm)
    if nw:
        ver = wapor_versions()[0]                      # prefer v3 (present-day record); v2 only if v3 is not cached
        for var in ("et", "ret", "npp"):
            a = get_wapor(var, ver, wapor_cache_count(ver))
            if a is not None:                          # variables a version does not provide are simply absent
                ctx["wapor_" + var] = a
    return ctx


@st.cache_resource(show_spinner="Computing layer…")
def get_layer(name, nc, ne, ns, nt, nv, ni=0, nsm=0, nw=0, nep=0):
    from utils import layers
    return layers.compute(name, layer_ctx(nc, ne, ns, nt, nv, ni, nsm, nw, nep))


def static_available() -> bool:
    return config.STATIC_CACHE.exists()


@st.cache_resource(show_spinner="Loading DEM, land cover and population…")
def get_static(_stamp: float = 0.0):
    from modules.static_layers import load_static
    return load_static(get_chirps(cache_count())[0])


def static_stamp() -> float:
    return config.STATIC_CACHE.stat().st_mtime if config.STATIC_CACHE.exists() else 0.0


def mod16_cache_count() -> int:
    return _count(config.MOD16_CACHE)


@st.cache_resource(show_spinner="Loading MOD16…")
def get_mod16(var: str, _version: int = 0):
    from modules.mod16 import load_mod16
    return load_mod16(var, get_chirps(cache_count())[0])


def smap_cache_count() -> int:
    return _count(config.SMAP_CACHE)


@st.cache_resource(show_spinner="Loading SMAP…")
def get_smap(var: str, _version: int = 0):
    from modules.smap import load_smap
    return load_smap(var, get_chirps(cache_count())[0])
