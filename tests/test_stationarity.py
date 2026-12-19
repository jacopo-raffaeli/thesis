import pandas as pd

from thesis_project.eda.stationarity import (
    classify_results,
    run_stationarity_tests,
    summarize_results,
)


def test_infeasible_adf_window_remains_missing():
    index = pd.date_range("2024-01-02 09:00", periods=40, freq="min", tz="Europe/Rome")
    series = pd.Series(1.0, index=index)

    results = run_stationarity_tests(series, frequencies=["60s"], trends=["c"])
    adf = results.loc[results["test"].eq("ADF")].iloc[0]
    assert adf["nobs"] == 40
    assert pd.isna(adf["stat"])
    assert pd.isna(adf["pvalue"])

    summary = summarize_results(classify_results(results)).iloc[0]
    assert summary["n_missing"] == 1
    assert summary["n_valid"] == 0
