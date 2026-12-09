from __future__ import annotations

import hashlib
import mimetypes
from pathlib import Path

import pandas as pd
import streamlit as st

from streamlit_app_v2.api_client import ApiError, predict_image
from streamlit_app_v2.components import page_heading, show_api_error
from streamlit_app_v2.config import DEMO_DIR, MAX_UPLOAD_MB


CLASS_FOLDERS = {
    "COVID": "COVID",
    "Lung Opacity": "Lung_Opacity",
    "Normal": "Normal",
    "Viral Pneumonia": "Viral Pneumonia",
}


def _sample_images(folder: str) -> list[Path]:
    sample_dir = DEMO_DIR / folder
    if not sample_dir.exists():
        return []
    return sorted(
        path for path in sample_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        and not path.stem.endswith("_mask")
    )


def _render_prediction(result: dict) -> None:
    probabilities = result.get("probabilities", {})
    if not probabilities:
        st.error("La réponse API ne contient pas les probabilités des classes.")
        return

    top, details = st.columns([1, 2])
    with top:
        st.metric("Classe prédite", result.get("prediction", "inconnue"))
        st.metric("Confiance", f"{float(result.get('confidence', 0)):.1%}")
        model = result.get("model", {})
        st.caption(
            f"Modèle {model.get('name', 'inconnu')} · version {model.get('version', 'inconnue')}"
        )
    with details:
        chart_data = pd.DataFrame(
            {"Classe": list(probabilities), "Probabilité": list(probabilities.values())}
        )
        st.bar_chart(chart_data, x="Classe", y="Probabilité")


def render() -> None:
    page_heading(
        "DÉMONSTRATION MLOPS",
        "Prédiction de radiographie",
        "Testez une radiographie avec la version actuellement promue champion dans MLflow.",
    )
    st.caption(f"Taille maximale acceptée : {MAX_UPLOAD_MB:g} Mo. L'image n'est pas conservée par l'interface.")

    source = st.radio(
        "Source de l'image",
        ["Échantillon de démonstration", "Importer une image"],
        horizontal=True,
    )

    image_bytes = None
    filename = ""
    content_type = "application/octet-stream"
    expected_class = None

    if source == "Échantillon de démonstration":
        selected_class = st.selectbox("Classe de l'échantillon", list(CLASS_FOLDERS))
        samples = _sample_images(CLASS_FOLDERS[selected_class])
        if samples:
            selected_path = st.selectbox("Image", samples, format_func=lambda path: path.name)
            image_bytes = selected_path.read_bytes()
            filename = selected_path.name
            content_type = mimetypes.guess_type(filename)[0] or content_type
            expected_class = selected_class
        else:
            st.info("Aucun échantillon de cette classe n'est inclus dans cette installation.")
    else:
        uploaded = st.file_uploader(
            "Radiographie pulmonaire",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            filename = uploaded.name
            content_type = uploaded.type or mimetypes.guess_type(filename)[0] or content_type

    image_signature = hashlib.sha256(image_bytes).hexdigest() if image_bytes else None
    prediction_context = image_signature
    if st.session_state.get("xray_prediction_context") != prediction_context:
        st.session_state.pop("xray_prediction", None)
        st.session_state.pop("xray_prediction_context", None)

    if image_bytes:
        image_column, action_column = st.columns([1, 1])
        with image_column:
            st.image(image_bytes, caption=filename, use_container_width=True)
        with action_column:
            if expected_class:
                st.caption(f"Classe connue de l'échantillon : {expected_class}")
            if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"L'image dépasse la limite de {MAX_UPLOAD_MB:g} Mo.")
            elif st.button("Lancer la prédiction", type="primary"):
                try:
                    with st.spinner("Le modèle analyse l'image…"):
                        result = predict_image(image_bytes, filename, content_type)
                    st.session_state["xray_prediction"] = result
                    st.session_state["xray_prediction_context"] = prediction_context
                except ApiError as error:
                    st.session_state.pop("xray_prediction", None)
                    st.session_state.pop("xray_prediction_context", None)
                    show_api_error(error)

    prediction = st.session_state.get("xray_prediction")
    if prediction:
        st.divider()
        _render_prediction(prediction)