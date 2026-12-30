# GreenLedger Module 2
Extract the module2 folder into D:\GL. Start Module 0 on port 8000. In your active environment run `python -m pip install -r requirements.txt` from module2, then `python module2.py`. Open http://127.0.0.1:8002. Select any existing farm. The CSV is append-only; latest entry for identical date and layer replaces that layer in calculations. Use one representative profile per date, with nonoverlapping contiguous layers covering 0–30 cm. Do not enter individual cores as separate profiles on the same date; aggregate representative measurements first. The area is fetched from Module 0, not typed by the farmer.

## Registration integration
In your existing module0/static/index.html, locate the successful POST /api/farms handler, after the response is checked and the farm ID is available. Add this line (the inspected OpenFreeMap version uses `data.farm_id`):

```js
window.location.href = 'http://127.0.0.1:8002/?farm_id=' + encodeURIComponent(data.farm_id);
```

Start Module 2 before registering. This redirects the same browser tab to the soil form. Back returns to the map. Back up your HTML first. If your local version differs, adapt the response variable. No existing files are overwritten by this package.

## Commands
`python module2.py --demo` calculates stocks from the separate synthetic CSV without contacting Module 0.
`python module2.py --farm-id FARM_...` prints stored data and results (Module 0 must run).

## Accounting limitations
SOC stock = OC percent * fine-earth bulk density (g/cm3) * layer thickness (cm) * (1 - coarse fragment volume fraction). Use compatible laboratory bulk-density definitions. Missing inputs remain unknown. First complete dated profile is a reference stock, not a crediting baseline; latest complete profile is compared to it. Gross stock change is signed and multiplied by area and 44/12. Fixed-depth comparisons can be biased by changing bulk density; equivalent soil mass, representative sampling, uncertainty, counterfactual baseline and other GHG sources are needed for crediting. Farmer estimates are unverified. No official credits or arbitrary point score are issued. Synthetic files are for testing only and are not merged into live CSV. No ML model is trained. Local single-process prototype, no authentication; do not expose publicly. CSV stores user data locally. No automatic changes to Module 1's legacy heuristic carbon score.
