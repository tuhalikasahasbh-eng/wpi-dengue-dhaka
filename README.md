# wpi-dengue-dhaka

Code and derived data for two versions of one study:

1. **Conference version (QPAIN 2027, IEEE, 6 pages):** *How Long Does the Water Stay? A Sentinel-1 Wet-Pass Index and Division-Level Dengue Admissions in Dhaka*. This is the revised version after the supervisor's review: the index is described as a **wet-pass index** (a frequency of wet passes, not a duration), and new analyses (cell 32) add season-partialled correlations, negative binomial robustness checks and forward-chaining validation.
2. **Journal version (Wiley, longer draft):** *How long does the water stay? A satellite-derived Water Persistence Index for urban waterlogging and its lagged association with dengue in Dhaka, Bangladesh*.

Both versions use the same data, the same index (WPI, defined below) and the same notebook cells 1-31; only the name of the index and the added analyses differ.

Authors: Tuhalika Saha, Fatema Akter Sujana, Md. Iftekharul Mobin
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
| `cell32_revision_analyses.py` | Cell 32 (QPAIN revision). Needs only `dhaka_multimodal_monthly.csv`; CPU, about 3 minutes. Season-partialled correlations, negative binomial robustness (VIF, Ljung-Box, no AR term, no year effects, leave-2023-out, distributed lag 0-2), deseasonalised Sentinel-1 vs Sentinel-2 agreement, passes per month, forward-chaining validation (1-month gap, eight tuning settings per model, count-scale and peak-month errors), and Figures 1, 3 and 5 of the QPAIN version. |
| `revision/` | Outputs of cell 32: `correlations.csv`, `nb_robustness.csv`, `vif.csv`, `misc.csv` (Ljung-Box, pass counts), `s1_s2_agreement.csv`, `passes_per_year.csv`, `forward_summary.csv`, `forward_preds.csv` and the three figures. |

## Wet-pass index / Water Persistence Index (short definition)

- A Sentinel-1 VV pixel is water when VV < -16 dB **and** it is at least 3 dB darker than that year's January-April median.
- Pixels with JRC Global Surface Water occurrence of 80% or more are masked as permanent water.
- WPI for a month = water passes in that month / all passes in that month.
- A pixel is persistently waterlogged when WPI >= 0.5 and it has at least 2 passes.
- The WPI is the **fraction of passes** that are wet, not a measure of how many days water stays. Passes per month: median 5 (range 2-8); only April 2024 had fewer than 3.

Study area: 90.33-90.50 E, 23.66-23.90 N (Dhaka). Period: 2019-2025.

## How to run

1. Open `dengue_wpi_pipeline.ipynb` in Google Colab and choose a GPU runtime (needed for cells 23-27).
2. In cell 1, set `GEE_PROJECT` to your own Google Earth Engine project.
3. Run cells 1-10. Cell 9 asks for `dengue_dhaka_monthly.csv`.
4. Run cells 11-21 for the statistical results and cells 22-27 for the deep-learning results. For cell 29 (about 1.5 hours on a T4), run cells 1, 2, 22 and 23 first.
5. For the QPAIN revision, run `cell32_revision_analyses.py` as a new cell after cell 21 (or on its own: set `REV_CSV` to the path of `dhaka_multimodal_monthly.csv` before running). It also needs `xgboost`, `scikit-learn` and `statsmodels`.

## Environment

- Platform: Google Colab, Python 3.13.18, Linux x86_64.
- Hardware: cells 1-22 and 30 run on a standard Colab CPU runtime; the deep-learning cells 23-29 were run on an NVIDIA T4 GPU (Colab runtime "T4 GPU"). Cell 29 (nested tuning of the recurrent models) took about 1.5 hours on the T4.
- Package versions (recorded by cell 30, see `requirements.txt`): earthengine-api 1.7.55, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, matplotlib 3.10.0, statsmodels 0.15.0, scikit-learn 1.6.1, xgboost 3.4.1, shap 0.54.1, torch 2.14.1, torchvision 0.29.1.
- Random seeds: deep-learning results are the mean and SD over seeds 0-4; XGBoost and random forest use random_state = 42.

## Where each result in the QPAIN version comes from

| Paper item | Content | Cell | Output file |
|---|---|---|---|
| Figure 1 | Workflow | 32 | `revision/fig1_workflow_qpain.png` |
| Figure 2 | Monsoon WPI maps per year | 11 | `fig3_wpi_maps.png` |
| Figure 3 | (a) Gi* hotspots, (b) Sentinel-1 vs Sentinel-2 | 11, 18, 32 | `revision/fig3_hot_s1s2.png` |
| Figure 4 | Monthly dengue, WPI and rainfall series | 13 | `fig4_timeseries.png` |
| Figure 5 | (a) Raw and season-partialled correlations, (b) forward-chaining forecasts | 32 | `revision/fig5_association_forecast.png` |
| Table I | Comparison with related studies | (literature) | - |
| Table II | Negative binomial robustness | 32 | `revision/nb_robustness.csv` |
| Table III | Forward-chaining validation | 32 | `revision/forward_summary.csv` |
| Table IV | Leave-one-year-out comparison of all models | 17, 27, 29 | `model_comparison.csv`, `dl_results.csv` |
| Table V | Deep-learning ablation | 24 | `tab_dl_ablation.tex` |
| Text, Section IV-B | Deseasonalised S1-S2 agreement, threshold sensitivity | 18, 32 | `revision/s1_s2_agreement.csv`, `tab_sensitivity.tex` |
| Text, Section IV-C | VIF, Ljung-Box | 32 | `revision/vif.csv`, `revision/misc.csv` |

Note: the negative binomial estimates in cell 32 are re-fitted by maximum likelihood (statsmodels `NegativeBinomial`), so the main WPI IRR is 0.60 (0.19-1.91); the GLM in cell 15 gave 0.59 (0.18-1.96).

## Where each result in the journal (Wiley) version comes from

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
