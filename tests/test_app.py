import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from predict import predict_species


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict_species(features)
    assert result in {"Setosa", "Versicolor", "Virginica"}
