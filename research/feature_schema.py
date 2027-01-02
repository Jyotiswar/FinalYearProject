"""Stable feature and target names, without raster or model dependencies."""
SPECTRAL = ['ndvi_mean','ndvi_std','ndvi_median','vegetation_fraction','blue_mean','green_mean','red_mean','nir_mean','exg_mean','tgi_mean','vari_mean','gli_mean','ngrdi_mean']
GEO = ['support_area_ha','support_perimeter_km','support_compactness']
FEATURES = SPECTRAL + GEO
TARGET = 'soc_tC_ha'
