from pathlib import Path
from typing import Any

import streamlit as st

from pipeline import (
    CLOSE_CALL_MARGIN,
    DEFAULT_FROZEN_PATH,
    load_bilstm_artifact,
    load_frozen_samples,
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


@st.cache_data(show_spinner=False)
def _cached_frozen_samples(path: str) -> tuple[list[dict[str, Any]], str | None]:
    return load_frozen_samples(path)


def get_frozen_samples() -> tuple[list[dict[str, Any]], str | None, str | None]:
    if not DEFAULT_FROZEN_PATH.exists():
        return (
            [],
            None,
            f"Missing file: `{DEFAULT_FROZEN_PATH}`. Run `python freeze_samples.py` and push it to GitHub.",
        )
    try:
        samples, captured_at = _cached_frozen_samples(str(DEFAULT_FROZEN_PATH))
        return samples, captured_at, None
    except Exception as exc:
        return [], None, f"Failed to load `{DEFAULT_FROZEN_PATH}`: {exc}"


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


def load_sample_into_form(sample: dict[str, Any]) -> None:
    st.session_state["summary_input"] = sample["summary"]
    st.session_state["description_input"] = sample["description"]
    st.session_state["active_sample"] = sample
    st.session_state["reveal_label"] = False
    st.session_state["prediction_bundle"] = None


def clear_form() -> None:
    st.session_state["summary_input"] = ""
    st.session_state["description_input"] = ""
    st.session_state["active_sample"] = None
    st.session_state["reveal_label"] = False
    st.session_state["prediction_bundle"] = None


def mark_manual_edit() -> None:
    # Detach frozen sample label and clear stale predictions if edited manually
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
    bordered: bool = True,
) -> None:
    container = st.container(border=True) if bordered else st.container()
    with container:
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

# --- Section 1: Frozen 20-report set (sample-1 to sample-20) ---
st.subheader("Sample reports (frozen set)")
samples, captured_at, samples_err = get_frozen_samples()

if samples_err:
    st.error(samples_err)
elif samples:
    if captured_at:
        st.caption(f"{len(samples)} fixed Bugzilla reports · snapshot from {captured_at[:10]}")

    active_name = (
        st.session_state["active_sample"]["name"]
        if st.session_state["active_sample"]
        else None
    )
    cols_per_row = 10
    for row_start in range(0, len(samples), cols_per_row):
        row_items = samples[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for offset, sample in enumerate(row_items):
            name = sample["name"]
            cols[offset].button(
                name,
                key=f"sample_btn_{name}",
                type="primary" if active_name == name else "secondary",
                width="stretch",
                help=f"Bug #{sample['id']}",
                on_click=load_sample_into_form,
                args=(sample,),
            )

st.divider()

# --- Section 2: Side-by-side Input and Prediction cards ---
input_col, pred_col = st.columns([1, 1], gap="large")

with input_col:
    with st.container(border=True):
        st.subheader("Issue report")

        active_sample = st.session_state["active_sample"]
        if active_sample:
            bug_id = active_sample["id"]
            bug_url = f"https://bugzilla.mozilla.org/show_bug.cgi?id={bug_id}"
            st.caption(f"Loaded **{active_sample['name']}** · [Bug #{bug_id}]({bug_url})")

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

        predict_col, clear_col = st.columns([1.2, 1])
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

with pred_col:
    with st.container(border=True):
        active_sample = st.session_state["active_sample"]
        header_col, reveal_col = st.columns([2, 1.3], vertical_alignment="center")
        with header_col:
            st.subheader("Prediction")
        with reveal_col:
            if active_sample:
                btn_text = (
                    "Hide actual label"
                    if st.session_state["reveal_label"]
                    else "Reveal actual label"
                )
                st.button(
                    btn_text,
                    on_click=toggle_reveal_label,
                    width="stretch",
                )

        if active_sample and st.session_state["reveal_label"]:
            st.info(f"Actual Bugzilla label: **{active_sample['type'].title()}**")

        bundle = st.session_state["prediction_bundle"]
        if not bundle:
            st.caption("Select a sample or enter a report, then click **Predict**.")
        else:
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
                    bordered=False,
                )
            elif choice == "BiLSTM":
                render_model_card(
                    "BiLSTM",
                    bundle["bilstm"],
                    bundle["bilstm_error"],
                    actual_label,
                    bordered=False,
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
