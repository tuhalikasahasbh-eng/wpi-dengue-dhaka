# wpi-dengue-dhaka

Code and derived data for the paper:

**How long does the water stay? A satellite-derived Water Persistence Index for urban waterlogging and its lagged association with dengue in Dhaka, Bangladesh**
Tuhalika Saha, Fatema Akter Sujana, Md. Iftekharul Mobin
Department of Computer Science, American International University-Bangladesh (AIUB)

## Files

| File | Content |
|---|---|
| `dengue_wpi_pipeline.ipynb` | Google Colab notebook. Cells 1-21 build the Water Persistence Index (WPI) from Sentinel-1 in Google Earth Engine, join climate and dengue data and run the statistical and machine-learning analyses. Cells 22-27 export the monthly WPI maps and run the deep-learning models (base CNN fusion, ablation, pretrained backbones, CNN+LSTM/BiLSTM, nested tuning, final comparison); cell 29 runs the nested tuning of CNN+LSTM and CNN+BiLSTM; cell 30 records package versions and redraws Figure 7; cell 31 redraws Figure 1 with the deep-learning branch. |
| `dhaka_multimodal_monthly.csv` | Monthly table, 2019-2025: city WPI, persistently waterlogged area (PWA), total wet area (TWA), Sentinel-2 water fraction, rainfall, temperature, humidity and dengue admissions (2022-2025). |
| `dengue_dhaka_monthly.csv` | Monthly dengue admissions for Dhaka division (year, month, cases), summed from the daily Kaggle file below. |
| `wpi_monthly.npy` | Monthly WPI maps on a 100 m grid, shape [84, 270, 179], NumPy float32, January 2019 to December 2025. |
| `wpi_monthly_index.csv` | One row per month of the map stack (year, month, number of Sentinel-1 scenes, map mean). |
| `model_comparison.csv` | Leave-one-year-out RMSE, MAE and R2 of all models in the paper. |
| `dl_results.csv` | All deep-learning runs (mean and SD over five seeds). |
| `dl_tuning_choices_rnn.csv` | Settings chosen by nested tuning for CNN+LSTM and CNN+BiLSTM (cell 29). |
| `requirements.txt` | Package versions of the Colab runtime (cell 30). |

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

## Environment

- Platform: Google Colab, Python 3.13.18, Linux x86_64.
- Hardware: cells 1-22 and 30 run on a standard Colab CPU runtime; the deep-learning cells 23-29 were run on an NVIDIA T4 GPU (Colab runtime "T4 GPU"). Cell 29 (nested tuning of the recurrent models) took about 1.5 hours on the T4.
- Package versions (recorded by cell 30, see `requirements.txt`): earthengine-api 1.7.55, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, matplotlib 3.10.0, statsmodels 0.15.0, scikit-learn 1.6.1, xgboost 3.4.1, shap 0.54.1, torch 2.14.1, torchvision 0.29.1.
- Random seeds: deep-learning results are the mean and SD over seeds 0-4; XGBoost and random forest use random_state = 42.

## Where each result in the paper comes from

Paper numbering follows the current draft. Every number in the text is a LaTeX macro written by the notebook: cell 20 writes the statistical numbers and cells 23-29 write the deep-learning numbers.

| Paper item | Content | Notebook cell | Output file |
|---|---|---|---|
| Figure 1 | Workflow (with the deep-learning branch) | 31 (first version: 12) | `fig2_workflow.png` |
| Figure 2 | Study area | 11 | `fig1_study_area.png` |
| Figure 3 | Monsoon WPI maps per year | 11 | `fig3_wpi_maps.png` |
| Figure 4 | Monthly dengue, WPI and rainfall series | 13 | `fig4_timeseries.png` |
| Figure 5 | Lag correlations and IRR forest plot | 14, 16 | `fig5_lag_irr.png` |
| Figure 6 | SHAP summary of XGBoost | 17 | `fig7_shap.png` |
| Figure 7 | RMSE of all models | 27, 29, 30 | `fig10_model_comparison.png` |
| Figure 8 | Getis-Ord Gi* hotspots | 11 | `fig9_hotspots.png` |
| Figure 9 | Sentinel-1 vs Sentinel-2 agreement | 18 | `fig8_s1_s2_agreement.png` |
| Table 1 | Comparison with related studies | (literature, Section 2) | - |
| Table 2 | Data sources | (text in the paper) | - |
| Table 3 | Descriptive statistics | 19 | `tab_descriptive.tex` |
| Table 4 | Negative binomial models | 15 | `tab_nb_model.tex` |
| Table 5 | XGBoost and random forest (LOYO) | 17 | `tab_ml.tex` |
| Table 6 | Comparison of all models | 27, 29 | `model_comparison.csv`, `dl_results.csv` |
| Table 7 | Deep-learning ablation | 24 | `tab_dl_ablation.tex` |
| Table 8 | Threshold sensitivity | 18 | `tab_sensitivity.tex` |
| Section 3.8 / Table 6 | Tuning choices of CNN+LSTM and CNN+BiLSTM | 29 | `dl_tuning_choices_rnn.csv` |

Cell 29 was run in a separate GPU session; its printed output is not saved in the notebook, but its results are saved in `dl_results.csv` and `dl_tuning_choices_rnn.csv`.

## Data sources

- Sentinel-1 GRD, Sentinel-2 SR, JRC Global Surface Water, CHIRPS, ERA5-Land, WorldPop and ESA WorldCover, all through Google Earth Engine.
- Dengue: *Daily Dengue Data of Bangladesh 2022-2025*, Kaggle (brownsugar297), CC BY 4.0, compiled from DGHS surveillance data:
  https://www.kaggle.com/datasets/brownsugar297/dengue-and-weather-data-bangladesh-20222025

## Citation

If you use this code or data, please cite the paper (citation details will be added after publication).
