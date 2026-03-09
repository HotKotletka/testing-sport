import os

import numpy as np
import pandas as pd
import pytest

from karate_ml_project.main import ProfessionalSportsAnalysis


@pytest.fixture
def analyzer():
    a = ProfessionalSportsAnalysis()
    a.load_sample_data()
    return a


def test_load_sample_data_structure(analyzer):
    assert isinstance(analyzer.data, pd.DataFrame)
    expected_columns = {
        "athlete",
        "group",
        "week",
        "avg_hr",
        "max_hr",
        "recovery_hr",
        "recovery_time_min",
        "sleep_quality",
        "fatigue_level",
        "training_load",
        "athlete_with_group",
    }
    assert expected_columns.issubset(analyzer.data.columns)
    assert len(analyzer.data) > 0


def test_train_ml_model_and_metrics(analyzer):
    model = analyzer.train_ml_model()
    assert model is not None
    assert "ml_accuracy" in analyzer.results
    assert 0.0 <= analyzer.results["ml_accuracy"] <= 1.0
    fi = analyzer.results["feature_importance"]
    assert not fi.empty
    assert set(fi["feature"]) == {
        "avg_hr",
        "max_hr",
        "recovery_hr",
        "recovery_time_min",
        "sleep_quality",
        "fatigue_level",
        "training_load",
    }


def test_predict_new_athlete(analyzer):
    analyzer.train_ml_model()
    sample_row = analyzer.data.iloc[0]
    features = [
        sample_row["avg_hr"],
        sample_row["max_hr"],
        sample_row["recovery_hr"],
        sample_row["recovery_time_min"],
        sample_row["sleep_quality"],
        sample_row["fatigue_level"],
        sample_row["training_load"],
    ]
    group_prediction, probabilities = analyzer.predict_new_athlete(features)
    assert group_prediction in {"КМС", "Новичок", "Травма"}
    assert isinstance(probabilities, np.ndarray)
    assert np.isclose(probabilities.sum(), 1.0)


def test_calculate_overtraining_score_range(analyzer):
    analyzer.calculate_overtraining_score()
    assert "overtraining_risk_percent" in analyzer.data.columns
    col = analyzer.data["overtraining_risk_percent"]
    assert col.between(0, 100).all()


def test_create_professional_dashboard_creates_file_and_summary(analyzer, tmp_path, monkeypatch):
    output_dir = tmp_path / "results"
    monkeypatch.setattr("os.makedirs", lambda path, exist_ok=True: output_dir.mkdir(parents=True, exist_ok=True))
    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        summary = analyzer.create_professional_dashboard()
    finally:
        os.chdir(original_cwd)
    assert summary["status"] == "success"
    assert "ml_accuracy" in summary
    assert "risk_range" in summary
    assert (output_dir / "professional_analysis_vertical.png").exists()


def test_generate_final_conclusions_structure(analyzer):
    analyzer.calculate_overtraining_score()
    analyzer.train_ml_model()
    result = analyzer.generate_final_conclusions()
    assert result["status"] == "success"
    assert result["athletes_analyzed"] > 0
    assert isinstance(result["risk_range"], str)

