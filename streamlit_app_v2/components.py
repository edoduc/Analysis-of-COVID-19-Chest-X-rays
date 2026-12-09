from __future__ import annotations

import streamlit as st


def page_heading(eyebrow: str, title: str, description: str) -> None:
    st.caption(eyebrow.upper())
    st.title(title)
    st.write(description)
    st.divider()


def show_api_error(error) -> None:
    if error.status_code == 429:
        st.warning("Le débit maximal est atteint. Attendez un instant avant de réessayer.")
    elif error.status_code == 413:
        st.error("L'image dépasse la taille maximale acceptée par le service.")
    elif error.status_code in (400, 422):
        st.error(f"L'image n'a pas été acceptée : {error}")
    else:
        st.error(f"Le service d'inférence est indisponible : {error}")