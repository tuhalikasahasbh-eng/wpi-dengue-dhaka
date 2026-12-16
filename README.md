# wpi-dengue-dhaka

Code and derived data for the paper:

**How long does the water stay? A satellite-derived Water Persistence Index for urban waterlogging and its lagged association with dengue in Dhaka, Bangladesh**
Tuhalika Saha, Fatema Akter Sujana, Md. Iftekharul Mobin
Department of Computer Science, American International University-Bangladesh (AIUB)

## Files

| File | Content |
|---|---|
| `dengue_wpi_pipeline.ipynb` | Google Colab notebook. Cells 1-21 build the Water Persistence Index (WPI) from Sentinel-1 in Google Earth Engine, join climate and dengue data and run the statistical and machine-learning analyses. Cells 22-27 export the monthly WPI maps and run the deep-learning models (base CNN fusion, ablation, pretrained backbones, CNN+LSTM/BiLSTM, nested tuning, final comparison); cell 29 runs the nested tuning of CNN+LSTM and CNN+BiLSTM. |
| `dhaka_multimodal_monthly.csv` | Monthly table, 2019-2025: city WPI, persistently waterlogged area (PWA), total wet area (TWA), Sentinel-2 water fraction, rainfall, temperature, humidity and dengue admissions (2022-2025). |
| `dengue_dhaka_monthly.csv` | Monthly dengue admissions for Dhaka division (year, month, cases), summed from the daily Kaggle file below. |
| `wpi_monthly.npy` | Monthly WPI maps on a 100 m grid, shape [84, 270, 179], NumPy float32, January 2019 to December 2025. |
| `wpi_monthly_index.csv` | One row per month of the map stack (year, month, number of Sentinel-1 scenes, map mean). |
| `model_comparison.csv` | Leave-one-year-out RMSE, MAE and R2 of all models in the paper. |
| `dl_results.csv` | All deep-learning runs (mean and SD over five seeds). |

## Water Persistence Index (short definition)

- A Sentinel-1 VV pixel is water when VV < -16 dB **and** it is at least 3 dB darker than that year's January-April median.
- Pixels with JRC Global Surface Water occurrence of 80% or more are masked as permanent water.
- WPI for a month = water passes in that month / all passes in that month.
- A pixel is persistently waterlogged when WPI >= 0.5 and it has at least 2 passes.

Study area: 90.33-90.50 E, 23.66-23.90 N (Dhaka). Period: 2019-2025.

## How to run

1. Open `dengue_wpi_pipeline.ipynb` in Google Colab and choose a GPU runtime (needed for cells 23-27).
2. In cell 1, set `GEE_PROJECT` to your own Google Earth Engine project.
3. Run cells 1-10. Cell 9 asks for `dengue_dhaka_monthly.csv`.
4. Run cells 11-21 for the statistical results and cells 22-27 for the deep-learning results. For cell 29 (about 1.5 hours on a T4), run cells 1, 2, 22 and 23 first.

## Data sources

- Sentinel-1 GRD, Sentinel-2 SR, JRC Global Surface Water, CHIRPS, ERA5-Land, WorldPop and ESA WorldCover, all through Google Earth Engine.
- Dengue: *Daily Dengue Data of Bangladesh 2022-2025*, Kaggle (brownsugar297), CC BY 4.0, compiled from DGHS surveillance data:
  https://www.kaggle.com/datasets/brownsugar297/dengue-and-weather-data-bangladesh-20222025

## Citation

If you use this code or data, please cite the paper (citation details will be added after publication).
