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
            @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&display=swap');
                        
            [data-testid="stSidebarCollapseButton"] span { display: none; }

            html, body, [class*="css"] { font-family: 'DM Mono', monospace; }
            .block-container { padding-top: 0.8rem; padding-bottom: 0.8rem; max-width: 97%; }

            div[data-testid="stMetric"] {
                background: #0F1117;
                padding: 12px 16px;
                border-radius: 8px;
                border: 1px solid #2A3050;
                min-height: 90px;
                display: flex;
                flex-direction: column;
                justify-content: center;
            }
            div[data-testid="stMetricValue"] { font-size: 1.55rem !important; font-weight: 700 !important; font-family: 'Syne', sans-serif !important; color: #F1F5F9 !important; }
            div[data-testid="stMetricLabel"] { font-size: 0.65rem !important; color: #64748B !important; text-transform: uppercase; letter-spacing: 0.08em; }
            div[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

            [data-testid="stSidebar"] { background: #0A0C12; border-right: 1px solid #1E2130; }
            [data-testid="stSidebar"] * { font-family: 'DM Mono', monospace; }

            h1 { font-family: 'Syne', sans-serif !important; font-weight: 800 !important; letter-spacing: -0.03em; color: #F1F5F9 !important; margin-bottom: 4px !important; }
            h3, h4 { font-family: 'DM Mono', monospace !important; font-size: 0.68rem !important; color: #475569 !important;
                    text-transform: uppercase; letter-spacing: 0.12em; font-weight: 500 !important; margin-bottom: 0.7rem !important; margin-top: 0 !important; }
            hr { margin: 0.3rem 0 0.8rem 0; border-color: #1E2130; }

            div[data-testid="stProgress"] > div { background: #1E2130; border-radius: 2px; height: 3px; }
            div[data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #4A90E2, #34D399); border-radius: 2px; }

            .stSelectbox label { font-family: 'DM Mono', monospace !important; font-size: 0.68rem !important; color: #475569 !important; text-transform: uppercase; letter-spacing: 0.08em; }

            .badge-container { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 12px; }
            .badge-util, .badge-crea, .badge-clar, .badge-warn { padding: 3px 10px; border-radius: 4px; font-size: 0.72em; font-family: 'DM Mono', monospace; border: 1px solid; }
            .badge-util { background: rgba(52,211,153,0.08); color: #34d399; border-color: rgba(52,211,153,0.2); }
            .badge-crea { background: rgba(167,139,250,0.08); color: #a78bfa; border-color: rgba(167,139,250,0.2); }
            .badge-clar { background: rgba(96,165,250,0.08); color: #60a5fa; border-color: rgba(96,165,250,0.2); }
            .badge-warn { background: rgba(251,191,36,0.08); color: #fbbf24; border-color: rgba(251,191,36,0.2); }

            .rank-highlight { color: #4A90E2; font-family: 'Syne', sans-serif; }
            .mono-sm { font-family: 'DM Mono', monospace; font-size: 0.68rem; color: #475569; }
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


