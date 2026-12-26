"""Headless Streamlit AppTest smoke tests across all ChurnIQ pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"


@pytest.mark.parametrize(
    "rel_path",
    [
        "streamlit_app.py",
        "pages/1_Dashboard.py",
        "pages/2_Predict.py",
        "pages/3_Batch_Prediction.py",
        "pages/4_Model_Insights.py",
    ],
)
def test_streamlit_pages_render_without_exceptions(rel_path: str) -> None:
    """Verify every Streamlit page boots and renders cleanly without runtime errors."""
    page_path = APP_DIR / rel_path
    assert page_path.is_file()

    at = AppTest.from_file(str(page_path), default_timeout=20)
    at.run()
    assert not at.exception, f"{rel_path} raised exception: {at.exception}"


def test_predict_page_individual_prediction_flow() -> None:
    """Verify submitting a customer profile on 2_Predict.py renders prediction and SHAP outputs."""
    from src.config import MODEL_METADATA_PATH, MODEL_PATH

    if not MODEL_PATH.is_file() or not MODEL_METADATA_PATH.is_file():
        pytest.skip("Trained model artifacts are required for prediction UI test.")

    at = AppTest.from_file(str(APP_DIR / "pages/2_Predict.py"), default_timeout=20)
    at.run()
    assert not at.exception

    predict_buttons = [btn for btn in at.button if "Predict" in btn.label]
    assert len(predict_buttons) == 1
    predict_buttons[0].click().run()

    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Churn Probability" in metric_labels
    assert "Predicted Classification" in metric_labels
    assert "Risk Category" in metric_labels
    assert "Classification Threshold" in metric_labels
