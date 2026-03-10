import streamlit as st
import plotly.express as px
import pandas as pd
from Accueil import df_conv, df_react, model_structure
from data.data_manager import nbtotalconv, nbreactrow, satisfaction


st.set_page_config(page_title="Cockpit IA Culturelles", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 98%; }
    div[data-testid="stMetric"] { background-color: #1A1C24; padding: 10px 15px; border-radius: 8px; border: 1px solid #2B2D3A; }
    [data-testid="stSidebar"] { background-color: #12141A; border-right: 1px solid #2B2D3A; }
    h3, h4 { color: #E2E8F0; font-weight: 500 !important; font-size: 1.1rem !important; }
    .badge-container { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 20px; }
    .badge-util { background-color: rgba(52, 211, 153, 0.15); color: #34d399; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(52, 211, 153, 0.3); }
    .badge-crea { background-color: rgba(167, 139, 250, 0.15); color: #a78bfa; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(167, 139, 250, 0.3); }
    .badge-clar { background-color: rgba(96, 165, 250, 0.15); color: #60a5fa; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(96, 165, 250, 0.3); }
    .badge-warn { background-color: rgba(251, 191, 36, 0.15); color: #fbbf24; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(251, 191, 36, 0.3); }
    </style>
    """, unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## ⚙️ Contrôle")
    if model_structure:
        families = sorted(list(model_structure.keys()))
        selected_family = st.selectbox("Modèle :", families, index=0)
        versions = sorted(model_structure.get(selected_family, []))
        version_options = ["Tous"] + versions if versions else ["Tous"]
        selected_version = st.selectbox("Version :", version_options)
        st.divider()
    else:
        st.error("Données non chargées.")
        selected_family, selected_version = "Inconnu", "Tous"

st.title(selected_family)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Version / Taille", selected_version, None)
kpi2.metric("Conversations", nbtotalconv(df_conv, selected_family, selected_version))
kpi3.metric("Classement Culturel", "-", None)
kpi4.metric("Satisfaction", satisfaction(df_react, selected_family, selected_version), help=nbreactrow(df_react, selected_family, selected_version))

st.markdown("<br>", unsafe_allow_html=True)
col_left, col_right = st.columns([1.2, 1])

with col_left:
    with st.container(border=True):
        st.markdown("#### 🎨 Répartition des Usages Culturels")
        st.info("Données en attente...")

    with st.container(border=True):
        st.markdown("#### ✨ Profil Créatif & Engagement")
        eng1, eng2, eng3 = st.columns(3)
        eng1.metric("Tours de parole", "-", None)
        eng2.metric("Taux de Pouces 👍", "-", None)
        eng3.metric("Commentaires", "-", None)
        st.markdown("""
            <div class='badge-container'>
                <span class='badge-util'>🎯 Utilité</span>
                <span class='badge-crea'>✨ Créativité</span>
                <span class='badge-clar'>📖 Clarté</span>
                <span class='badge-warn'>⚠️ Consignes</span>
            </div>
            """, unsafe_allow_html=True)

with col_right:
    with st.container(border=True):
        st.markdown("#### 🌱 Empreinte & Frugalité")
        eco1, eco2 = st.columns(2)
        eco1.metric("Conso. Électrique", "-", None)
        eco2.metric("Volume généré", "-", None)
        st.info("Graphique en attente...")

    with st.container(border=True):
        st.markdown("#### 💬 Derniers retours utilisateurs")
        st.empty()
        st.caption("Aucun retour disponible.")