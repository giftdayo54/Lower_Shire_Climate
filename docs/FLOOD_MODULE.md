# Sentinel-1 Flood Monitor

Produces **remotely sensed** open-water flood extent from Sentinel-1 SAR. It never mixes this with modelled (e.g. HEC-RAS) or forecast
flood extents, and it is not an official flood declaration. Requires Earth Engine (docs/GEE_AUTH.md); there is no substitute data source.

## Workflow
1. **Windows**: choose an *event* window (a few days to ~4 weeks) and a *reference* window that was dry and not flooded (default: the previous
   June–September). *List acquisitions* shows exactly which Sentinel-1 images exist in each window and picks an orbit pass direction that has
   images in both; before/after images must come from the same pass so viewing geometry matches.
2. **Run**: set thresholds (defaults: change < −3 dB, open water < −15 dB VV, speckle 50 m, slope < 5°, JRC occurrence ≥ 90% = permanent water,
   ≥ 8 connected pixels). The run computes per-district flooded area, S1 coverage, flooded cropland/built-up (ESA WorldCover 2021) and population in flooded cells (WorldPop).
3. **Map / Results**: layers for the after, before, change image, permanent water, reference-window water and the flood extent. *Blank means not observed,
   not dry.* Download statistics (CSV), a **run record (JSON with parameters and image IDs)** and a flood GeoTIFF (EE direct-download limit ~32 MB).
4. **Sensitivity**: nine runs over alternative thresholds; the spread is your threshold uncertainty.
5. **Event monitor**: flooded area per district per window (windows without images are skipped, never filled).

## Choosing parameters
* Water threshold: −15 to −18 dB (VV) typical; lower VV values are stricter. If obviously dry dark surfaces appear, tighten it.
* Change threshold: −3 dB is common; smaller magnitude (−2.5) adds sensitivity and false positives.
* VH is less sensitive to wind roughening but has lower contrast over water; try both and compare.
* Reference window: avoid periods with standing water or heavy crop-cycle changes you do not want counted as change.

## Validate before quoting numbers
Compare with an independent reference for at least one known event (for example widely reported flood events in southern Malawi such as March 2019 or March 2023):
a cloud-free Sentinel-2 water index image, gauge records, or agency/field extent. Report the sensitivity range, coverage, and that flooded vegetation is under-detected,
so flooded cropland (including cane) is a **minimum**.

## What is not covered
Flooded vegetation detection, urban flooding, optical or coherence-based methods, hydraulic modelling and forecasting. The data model keeps room for these as separate layers.
