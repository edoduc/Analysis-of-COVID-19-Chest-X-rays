from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app_v2.components import page_heading
from streamlit_app_v2.config import FIGURES_DIR, ROOT_DIR


RESULT_FILES = {
    "KNN": ROOT_DIR / "models" / "k_nearest_neighbors" / "knn_results.csv",
    "SVM": ROOT_DIR / "models" / "support_vector_machine" / "svm_results.csv",
    "XGBoost": ROOT_DIR / "models" / "xgboost" / "xgb_results.csv",
}


def render() -> None:
    page_heading(
        "Évaluation expérimentale",
        "Comparer les modèles",
        "Les tableaux proviennent des résultats versionnés du dépôt; les scores sont affichés tels qu'ils ont été produits.",
    )

    synthesis = FIGURES_DIR / "8-synthesis_results.png"
    if synthesis.exists():
        st.image(synthesis, caption="Synthèse comparative des expériences")

    family = st.selectbox("Famille de modèle", list(RESULT_FILES))
    result_path = RESULT_FILES[family]
    if not result_path.exists():
        st.warning(f"Le fichier de résultats {result_path.name} n'est pas disponible dans cette installation.")
    else:
        results = pd.read_csv(result_path)
        if "f1_macro" in results.columns and not results.empty:
            best = results.loc[results["f1_macro"].idxmax()]
            metric, config = st.columns([1, 2])
            metric.metric("Meilleur F1 macro du fichier", f"{best['f1_macro']:.3f}")
            config.caption(f"Configuration : {best.get('dataset', 'non spécifiée')}")
            if "accuracy" in best:
                config.caption(f"Accuracy : {best['accuracy']:.3f}")
        st.dataframe(results, hide_index=True, use_container_width=True)

    st.subheader("Apprentissage ResNet-50")
    history_path = ROOT_DIR / "models" / "resnet50" / "resnet50_history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path)
        metric_columns = [column for column in ("train_f1", "val_f1") if column in history]
        if metric_columns:
            history.index = pd.RangeIndex(1, len(history) + 1, name="Époque")
            st.line_chart(history[metric_columns], y_label="F1-score")
        with st.expander("Historique complet"):
            st.dataframe(history, hide_index=True, use_container_width=True)

    st.subheader("Rapports de classification")
    report_options = {
        "ResNet-50": "7.2.1-resnet50_classification_report.png",
        "SVM": "5.2.1-svm_classification_report.png",
        "KNN": "5.2.2-knn_classification_report.png",
        "XGBoost": "6.1.1-xgb_classification_report.png",
    }
    report_name = st.selectbox("Rapport", list(report_options))
    report_path = FIGURES_DIR / report_options[report_name]
    if report_path.exists():
        st.image(report_path, caption=f"Rapport de classification · {report_name}")