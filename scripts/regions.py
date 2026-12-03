"""Wind study regions: 128 x 128 boxes on the CONUS404 4 km grid. Select with WIND_DOMAIN (default US).
US keeps the original file names; other regions get a _<DOMAIN> suffix (SFX) on caches and derived files."""
import os

REGIONS = {
    "US": dict(name="southern Great Plains", y0=386, x0=572, centre=(37.0, 260.0),
               asos=["KS_ASOS", "OK_ASOS", "TX_ASOS", "CO_ASOS", "NM_ASOS"]),
    "NY": dict(name="upstate New York", y0=626, x0=1057, centre=(43.75, 284.45),  # box centred on the wind farm
               asos=["NY_ASOS", "VT_ASOS", "PA_ASOS", "MA_ASOS", "CT_ASOS", "NH_ASOS", "NJ_ASOS"],
               site=("Maple Ridge wind farm", 43.75, -75.55)),
}
DOM = os.environ.get("WIND_DOMAIN", "US")
R = REGIONS[DOM]
SFX = "" if DOM == "US" else f"_{DOM}"
