import streamlit as st
import os
from data.data_manager import load_data, get_home_kpis, get_mod_info


df_conv, df_votes, df_react, model_structure = load_data()
modinfo = get_mod_info()

if __name__ == "__main__":
    st.set_page_config(page_title="IA Culturelles - Accueil", layout="wide")




    total_conversations, total_families = get_home_kpis(df_conv, model_structure)

    st.markdown("""
        <style>
            [data-testid="stSidebar"] { background-color: #1a1c23; }
            [data-testid="stSidebarNav"]::before {
                content: "📊 IA STATS";
                margin-left: 20px;
                margin-top: 20px;
                font-size: 30px;
                font-weight: bold;
                color: #3b82f6;
            }
            [data-testid="stSidebarNav"] ul { padding-top: 20px; }
            [data-testid="stMetric"] {
                background-color: #1a1c23;
                border: 1px solid #2d3139;
                padding: 15px;
                border-radius: 10px;
            }
            div[data-testid="stMetric"] > label { color: #94a3b8; }
        </style>
    """, unsafe_allow_html=True)

    st.title("🎨 Bienvenue sur le Dashboard des IA Culturelles")

    st.markdown("""
    ### Saison 4 - Open Data University
    Ce projet analyse les données de la plateforme **Compar:IA** pour le Ministère de la Culture.

    **Utilisez le menu à gauche pour naviguer vers les pages d'analyse.**
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Conversations", f"{total_conversations:,}".replace(",", " "))
    col2.metric("Familles de modèles", total_families)
    col3.metric("Fichiers traités", "2 Go")

    st.markdown("---")

    col_info_1, col_info_2 = st.columns(2)

    with col_info_1:
        st.markdown("""
        ### 🎯 Objectifs du projet
        1. **Analyse de biais :** Identifier les biais culturels et linguistiques dans les réponses des IA.
        2. **Statistiques IA :** Fournir des statistiques descriptives et une estimation de l'empreinte carbone.
        """)

    with col_info_2:
        st.markdown("""
        ### 🛠️ Méthodologie
        - **Source :** Données Compar:IA nettoyées via Polars.
        - **Structure :** Séparation automatique Familles / Versions par Regex.
        - **Analyse :** Traitement des fichiers `conv.parquet` et `react.parquet`.
        """)


