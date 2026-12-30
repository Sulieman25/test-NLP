from pathlib import Path
from typing import Any

import requests
import streamlit as st

from pipeline import (
    CLOSE_CALL_MARGIN,
    fetch_latest_samples,
    load_bilstm_artifact,
    load_logreg_artifact,
    predict_bilstm,
    predict_logreg,
    preprocess_text,
)

LOGREG_PATH = Path("models/firefox_classifier.joblib")
BILSTM_PATH = Path("models/firefox_bilstm.pt")
MODEL_OPTIONS = ["Logistic Regression", "BiLSTM", "Both (Side-by-Side)"]

st.set_page_config(page_title="Firefox Issue Classifier", layout="wide")


@st.cache_resource
def _cached_logreg(path: str) -> dict[str, Any]:
    return load_logreg_artifact(path)


@st.cache_resource
def _cached_bilstm(path: str) -> dict[str, Any]:
    return load_bilstm_artifact(path)


def get_logreg_model() -> tuple[dict[str, Any] | None, str | None]:
    if not LOGREG_PATH.exists():
        return None, f"Missing file: `{LOGREG_PATH}`"
    try:
        return _cached_logreg(str(LOGREG_PATH)), None
    except Exception as exc:
        return None, f"Failed to load Logistic Regression model: {exc}"


def get_bilstm_model() -> tuple[dict[str, Any] | None, str | None]:
    if not BILSTM_PATH.exists():
        return None, f"Missing file: `{BILSTM_PATH}`"
    try:
        return _cached_bilstm(str(BILSTM_PATH)), None
    except Exception as exc:
        return None, f"Failed to load BiLSTM model: {exc}"


@st.cache_data(ttl=600, show_spinner=False)
def get_api_samples() -> list[dict[str, Any]]:
    return fetch_latest_samples()


def init_state() -> None:
    defaults = {
        "summary_input": "",
        "description_input": "",
        "active_sample": None,
        "reveal_label": False,
        "prediction_bundle": None,
        "model_choice": "Both (Side-by-Side)",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_sample_into_form(sample_num: int, sample: dict[str, Any]) -> None:
    st.session_state["summary_input"] = sample["summary"]
    st.session_state["description_input"] = sample["description"]
    st.session_state["active_sample"] = {"num": sample_num, **sample}
    st.session_state["reveal_label"] = False
    st.session_state["prediction_bundle"] = None


def clear_form() -> None:
    st.session_state["summary_input"] = ""
    st.session_state["description_input"] = ""
    st.session_state["active_sample"] = None
    st.session_state["reveal_label"] = False
    st.session_state["prediction_bundle"] = None


def mark_manual_edit() -> None:
    # Detach API label and clear stale predictions if the user edits text manually
    st.session_state["active_sample"] = None
    st.session_state["reveal_label"] = False
    st.session_state["prediction_bundle"] = None


def toggle_reveal_label() -> None:
    st.session_state["reveal_label"] = not st.session_state["reveal_label"]


def render_model_card(
    title: str,
    result: dict[str, Any] | None,
    error: str | None,
    actual_label: str | None,
) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if error:
            st.error(error)
            return
        if result is None:
            st.info("No prediction available.")
            return

        st.markdown(f"### {result['label'].title()} — **:green[{result['confidence']:.1%}]**")

        if result["is_close_call"]:
            st.warning(
                f"Close call: {result['runner_up_label'].title()} is "
                f"{result['margin'] * 100:.1f} pp behind ({result['runner_up_confidence']:.1%})."
            )

        if actual_label:
            if result["label"] == actual_label:
                st.success(f"Match — actual label is {actual_label.title()}")
            else:
                st.error(f"Mismatch — actual label is {actual_label.title()}")


init_state()

st.title("Firefox Issue Classifier")
st.caption("Classifies Bugzilla Firefox reports as **defect**, **task**, or **enhancement**.")

# --- Section 1: Latest 20 Bugzilla API samples (7 defect / 7 task / 6 enhancement) ---
header_col, refresh_col = st.columns([5, 1])
with header_col:
    st.subheader("Sample reports (latest from Bugzilla API)")
with refresh_col:
    if st.button("Refresh", width="stretch"):
        get_api_samples.clear()
        st.rerun()

samples: list[dict[str, Any]] = []
try:
    with st.spinner("Fetching latest Firefox reports..."):
        samples = get_api_samples()
except requests.RequestException as exc:
    st.error(f"Could not fetch samples from Bugzilla API: {exc}")

if samples:
    active_num = (
        st.session_state["active_sample"]["num"]
        if st.session_state["active_sample"]
        else None
    )
    for row_start in (0, 10):
        row_items = samples[row_start : row_start + 10]
        if not row_items:
            continue
        cols = st.columns(10)
        for offset, sample in enumerate(row_items):
            num = row_start + offset + 1
            cols[offset].button(
                str(num),
                key=f"sample_btn_{num}",
                type="primary" if active_num == num else "secondary",
                width="stretch",
                help=f"Bug #{sample['id']}",
                on_click=load_sample_into_form,
                args=(num, sample),
            )

st.divider()

# --- Section 2: Manual / loaded report input ---
st.subheader("Issue report")

active_sample = st.session_state["active_sample"]
if active_sample:
    bug_id = active_sample["id"]
    bug_url = f"https://bugzilla.mozilla.org/show_bug.cgi?id={bug_id}"
    meta_col, reveal_col = st.columns([4, 1])
    with meta_col:
        st.markdown(f"Loaded **Sample {active_sample['num']}** · [Bug #{bug_id}]({bug_url})")
    with reveal_col:
        btn_text = "Hide actual label" if st.session_state["reveal_label"] else "Reveal actual label"
        st.button(btn_text, on_click=toggle_reveal_label, width="stretch")

    if st.session_state["reveal_label"]:
        st.info(f"Actual Bugzilla label: **{active_sample['type'].title()}**")

st.text_input(
    "Summary",
    key="summary_input",
    placeholder="Short summary of the Firefox issue...",
    on_change=mark_manual_edit,
)
st.text_area(
    "Description (optional)",
    key="description_input",
    height=170,
    placeholder="Steps to reproduce, context, or logs...",
    on_change=mark_manual_edit,
)

cleaned_preview = preprocess_text(
    st.session_state["summary_input"],
    st.session_state["description_input"],
)
with st.expander("Show cleaned text"):
    if cleaned_preview:
        st.code(cleaned_preview, language=None)
    else:
        st.caption("No text yet (or nothing remained after cleaning).")

st.radio(
    "Model",
    MODEL_OPTIONS,
    horizontal=True,
    key="model_choice",
)

predict_col, clear_col, _ = st.columns([1.2, 1, 4])
predict_clicked = predict_col.button("Predict", type="primary", width="stretch")
clear_col.button("Clear", on_click=clear_form, width="stretch")

if predict_clicked:
    if not cleaned_preview:
        st.session_state["prediction_bundle"] = None
        st.warning("Enter a summary or description with text remaining after cleaning.")
    else:
        lr_artifact, lr_err = get_logreg_model()
        bl_artifact, bl_err = get_bilstm_model()

        lr_result = predict_logreg(cleaned_preview, lr_artifact) if lr_artifact else None
        bl_result = predict_bilstm(cleaned_preview, bl_artifact) if bl_artifact else None

        st.session_state["prediction_bundle"] = {
            "logreg": lr_result,
            "logreg_error": lr_err,
            "bilstm": bl_result,
            "bilstm_error": bl_err,
        }

# --- Section 3: Prediction output ---
bundle = st.session_state["prediction_bundle"]
if bundle:
    st.subheader("Prediction")
    actual_label = (
        active_sample["type"]
        if active_sample and st.session_state["reveal_label"]
        else None
    )
    choice = st.session_state["model_choice"]

    if choice == "Logistic Regression":
        render_model_card(
            "Logistic Regression (TF-IDF)",
            bundle["logreg"],
            bundle["logreg_error"],
            actual_label,
        )
    elif choice == "BiLSTM":
        render_model_card(
            "BiLSTM",
            bundle["bilstm"],
            bundle["bilstm_error"],
            actual_label,
        )
    else:
        if bundle["logreg"] and bundle["bilstm"]:
            if bundle["logreg"]["label"] == bundle["bilstm"]["label"]:
                st.success(f"Both models agree: **{bundle['logreg']['label'].title()}**")
            else:
                st.warning(
                    f"Models disagree: Logistic Regression predicts "
                    f"**{bundle['logreg']['label'].title()}** vs. BiLSTM predicts "
                    f"**{bundle['bilstm']['label'].title()}**."
                )

        col_lr, col_bl = st.columns(2)
        with col_lr:
            render_model_card(
                "Logistic Regression (TF-IDF)",
                bundle["logreg"],
                bundle["logreg_error"],
                actual_label,
            )
        with col_bl:
            render_model_card(
                "BiLSTM",
                bundle["bilstm"],
                bundle["bilstm_error"],
                actual_label,
            )

    st.caption(
        f"Scores are from class-weighted models (close-call warning triggers below "
        f"{int(CLOSE_CALL_MARGIN * 100)} pp gap between the top two classes)."
    )
