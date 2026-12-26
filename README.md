# season-conformal
Experiments for "Season-reliable conformal prediction intervals for crop yields under climate shift".

    pip install -r requirements.txt
    python benchmark.py results          # crop benchmark, a few minutes
    python season_conformal.py results   # India and US Corn Belt yields, about one hour on four cores
    python robustness.py results         # quantile regression, severity and forecast tests, about two hours

All scripts download pinned public inputs, check their SHA-256 sums and use fixed seeds.
`season-conformal-experiments.ipynb` and `robustness-experiments.ipynb` run the yield experiments on Kaggle (Internet must be switched on).

`results/` holds the output behind the paper:
- `benchmark_runs.csv`, `benchmark_diag.csv`: crop benchmark (Table 2, Fig. 2, Table S6)
- `season_conformal_results.json`: summary results for both countries (US values rounded to four decimals)
- `robustness_methods.csv`, `robustness_comparisons.csv`: Table 5 and Tables S8 and S9
- `India_*.csv`: detailed results for India; rerun the script to get the same files for the US

Data credits: Directorate of Economics and Statistics (India), NASA POWER, SoilGrids 2.0 (CC BY 4.0), Khaki et al. (2020). The data are not redistributed here.
