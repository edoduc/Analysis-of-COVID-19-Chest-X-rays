from __future__ import annotations

import streamlit as st

from streamlit_app_v2.api_client import ApiError, get_health
from streamlit_app_v2.components import page_heading
from streamlit_app_v2.config import load_project_config


def render() -> None:
    page_heading(
        "Architecture de service",
        "Du registre à l'inférence",
        "Une interface de présentation, une API stateless et un point d'entrée HTTPS avec load balancing.",
    )

    st.code(
        "Navigateur --HTTPS--> Nginx --/--> Streamlit\n"
        "Streamlit --réseau interne--> Nginx --/predict--> API x3\n"
        "Nginx --/api/*--> API x3 --chargement du modèle--> MLflow",
        language="text",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Services")
        st.markdown(
            """
            - **Nginx** : TLS, reverse proxy, limitation de débit et journalisation des upstreams.
            - **Streamlit** : parcours de présentation et client HTTP de l'API; aucun poids n'est chargé ici.
            - **FastAPI** : validation de l'image et prédiction; trois réplicas derrière Nginx.
            - **MLflow** : registre et tracking; instance unique avec backend SQLite dans l'environnement actuel.
            - **DVC** : versionnement des jeux de données et partage des snapshots MLflow.
            """
        )
    with right:
        st.subheader("Modèle actuellement servi")
        try:
            health = get_health()
        except ApiError as error:
            st.error(f"Impossible de lire l'état de l'API : {error}")
        else:
            model = health.get("model", {})
            st.metric("API", health.get("status", "inconnue"))
            st.write(f"**Modèle :** {model.get('name', 'inconnu')}")
            st.write(f"**Version :** {model.get('version', 'inconnue')}")
            st.write(f"**Famille :** {model.get('model_family', 'non renseignée')}")
            if model.get("split_manifest_md5"):
                st.caption(f"Split manifest : `{model['split_manifest_md5']}`")

    st.subheader("Paramètres de projet")
    config = load_project_config()
    settings = config.get("models", {})
    setting_columns = st.columns(4)
    setting_columns[0].metric("Taille prétraitement", config.get("image_size", "—"))
    setting_columns[1].metric("Taille modèle", config.get("model_image_size", "—"))
    setting_columns[2].metric("Seed", settings.get("seed", "—"))
    setting_columns[3].metric("Seuil d'inscription", config.get("registration", {}).get("min_val_f1_macro", "—"))
    with st.expander("Configuration complète (config.json)"):
        st.json(config)

    st.info(
        "Cette interface expose l'état et les choix du projet; elle ne lance pas "
        "d'entraînement et ne modifie ni MLflow ni les données DVC."
    )