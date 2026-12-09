from __future__ import annotations

import streamlit as st

from streamlit_app_v2.api_client import ApiError, get_health
from streamlit_app_v2.components import page_heading
from streamlit_app_v2.config import FIGURES_DIR


def render() -> None:
    page_heading(
        "Projet de vision par ordinateur",
        "Radiographies pulmonaires",
        "Une exploration des approches ML et deep learning, jusqu'à une API de prédiction déployable.",
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Images", "21 165")
    metric_columns[1].metric("Classes", "4")
    metric_columns[2].metric("Familles de modèles", "ML + DL")
    metric_columns[3].metric("Service", "FastAPI · MLflow")

    st.subheader("Du jeu de données au service")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(
            """
            Le projet compare des modèles classiques basés sur des caractéristiques
            d'image et des modèles convolutifs. Les données suivent un split figé;
            l'API sert le modèle sélectionné dans MLflow, derrière Nginx et HTTPS.

            **Parcours**
            - Explorer les données et le prétraitement.
            - Comparer les résultats mesurés sur le projet.
            - Envoyer une radiographie au service et examiner sa réponse.
            """
        )
    with right:
        summary = FIGURES_DIR / "8-synthesis_results.png"
        if summary.exists():
            st.image(summary, caption="Synthèse comparative des résultats")
        else:
            st.info("La figure de synthèse n'est pas présente dans cette installation.")

    st.subheader("Modèle servi")
    try:
        health = get_health()
    except ApiError as error:
        st.error(f"L'API n'est pas joignable : {error}")
        return

    model = health.get("model", {})
    status_columns = st.columns(3)
    status_columns[0].metric("État API", health.get("status", "inconnu"))
    status_columns[1].metric("Modèle", model.get("name", "indisponible"))
    status_columns[2].metric("Version servie", model.get("version", "inconnue"))