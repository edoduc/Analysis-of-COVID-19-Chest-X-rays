from __future__ import annotations

import streamlit as st
import pandas as pd

from streamlit_app_v2.components import page_heading
from streamlit_app_v2.config import FIGURES_DIR, load_project_config


CLASS_COUNTS = {
    "Normal": 10192,
    "Lung Opacity": 6012,
    "COVID": 3616,
    "Viral Pneumonia": 1345,
}


def render() -> None:
    page_heading(
        "Données et protocole",
        "Une comparaison reproductible",
        "Le même manifeste de splits sert de référence aux expériences et à l'évaluation.",
    )

    st.subheader("Répartition du jeu de données")
    counts = pd.DataFrame(
        {"Classe": list(CLASS_COUNTS), "Images": list(CLASS_COUNTS.values())}
    )
    st.bar_chart(counts, x="Classe", y="Images", horizontal=True)

    distribution_figure = FIGURES_DIR / "3.2-distribution_data_class.png"
    if distribution_figure.exists():
        st.image(distribution_figure, caption="Distribution des classes du dataset")

    st.subheader("Prétraitement et représentations")
    preprocessing, features = st.columns(2)
    with preprocessing:
        st.markdown(
            """
            **Prétraitement**
            - Conversion en niveaux de gris et redimensionnement à 299 × 299.
            - Prétraitement avec masques ou sans masques selon l'expérience.
            - Recadrage, puis amélioration locale du contraste par CLAHE.
            - En deep learning, adaptation à la taille d'entrée du modèle.
            """
        )
        processed = FIGURES_DIR / "4-sample_data_processed.png"
        if processed.exists():
            st.image(processed, caption="Exemples après prétraitement")
    with features:
        st.markdown(
            """
            **Machine learning classique**
            - Statistiques d'intensité, LBP et HOG, seuls ou combinés.
            - SVM, KNN et XGBoost comparés sur les splits définis.

            **Deep learning**
            - ResNet-50 en transfer learning.
            - CNN personnalisé entraîné from scratch.
            """
        )

    config = load_project_config()
    models_config = config.get("models", {})
    split_columns = st.columns(3)
    split_columns[0].metric("Train", "70%")
    split_columns[1].metric("Validation", "10%")
    split_columns[2].metric("Test", f"{models_config.get('test_size', 0.2):.0%}")
    st.caption(
        "Les ratios train/validation/test proviennent du manifeste versionné; "
        "la valeur du test affichée ici est lue depuis config.json."
    )