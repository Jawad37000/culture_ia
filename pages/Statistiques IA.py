import streamlit as st
import polars as pl
import plotly.express as px
import pandas as pd
import os

st.set_page_config(page_title="Cockpit IA Culturelles", layout="wide", initial_sidebar_state="expanded")

@st.cache_data
def load_data():
    file_path = "data/cleaned/conv.parquet"
    if not os.path.exists(file_path):
        return None, {}

    df = pl.read_parquet(file_path)
    cols = df.columns
    col_ver_a = "param_a" if "param_a" in cols else "version_a"
    col_ver_b = "param_b" if "param_b" in cols else "version_b"

    models_a = df.select([pl.col("model_a_name").alias("family"), pl.col(col_ver_a).alias("version")])
    models_b = df.select([pl.col("model_b_name").alias("family"), pl.col(col_ver_b).alias("version")])
    all_models = pl.concat([models_a, models_b]).unique().sort("family")

    structure = {}
    for row in all_models.iter_rows(named=True):
        fam = row['family']
        ver = row['version']
        if fam not in structure: structure[fam] = []
        if ver and str(ver).strip() != "": structure[fam].append(ver)

    return df, structure

df_global, model_structure = load_data()

st.markdown("""
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 98%; }
    div[data-testid="stMetric"] { background-color: #1A1C24; padding: 10px 15px; border-radius: 8px; border: 1px solid #2B2D3A; }
    [data-testid="stSidebar"] { background-color: #12141A; border-right: 1px solid #2B2D3A; }
    h3, h4 { color: #E2E8F0; font-weight: 500 !important; font-size: 1.1rem !important; }
    .stChatMessage { background-color: #1A1C24; border-radius: 8px; padding: 0.5rem; }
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

fam_lower = selected_family.lower()
if any(x in fam_lower for x in ["mistral", "chocolatine", "camembert", "croissant", "vigogne"]):
    origin_flag, origin_type = "France 🇫🇷", "Souverain"
elif any(x in fam_lower for x in ["gpt", "llama", "claude", "gemini", "gemma"]):
    origin_flag, origin_type = "États-Unis 🇺🇸", "Propriétaire"
elif any(x in fam_lower for x in ["qwen", "yi", "deepseek"]):
    origin_flag, origin_type = "Chine 🇨🇳", "Propriétaire"
else:
    origin_flag, origin_type = "International 🌍", "Open Source"

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Version / Taille", selected_version, "Paramètres")
kpi2.metric("Origine", origin_flag, origin_type)
kpi3.metric("Classement Culturel", "3ème / 24", "+2 places")
kpi4.metric("Satisfaction", "82%", "+2.5%")

st.markdown("<br>", unsafe_allow_html=True)
col_left, col_right = st.columns([1.2, 1])

with col_left:
    with st.container(border=True):
        st.markdown("#### 🎨 Répartition des Usages Culturels")
        df_usages = pd.DataFrame({"Catégories": ["Patrimoine", "Spectacles", "Arts", "Linguistique"], "Proportion": [45, 20, 15, 20]})
        fig = px.pie(df_usages, values='Proportion', names='Catégories', hole=0.6, color_discrete_sequence=px.colors.sequential.Teal)
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=220, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
        st.plotly_chart(fig, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### ✨ Profil Créatif & Engagement")
        eng1, eng2, eng3 = st.columns(3)
        eng1.metric("Tours de parole", "4.2", "+1.1 vs Moy")
        eng2.metric("Taux de Pouces 👍", "68%", "Très apprécié")
        eng3.metric("Commentaires", "142", "Actif")
        st.markdown("<div class='badge-container'><span class='badge-util'>🎯 Utilité : +15% vs Moyenne</span><span class='badge-crea'>✨ Créativité : Top 3 des modèles</span><span class='badge-clar'>📖 Clarté : Standard (-2%)</span><span class='badge-warn'>⚠️ Suivi consignes : À surveiller</span></div>", unsafe_allow_html=True)

with col_right:
    with st.container(border=True):
        st.markdown("#### 🌱 Empreinte & Frugalité")
        eco1, eco2 = st.columns(2)
        eco1.metric("Conso. Électrique", "0.012 kWh", "Basé sur total_conv_kwh", delta_color="inverse")
        eco2.metric("Volume généré", "850 tokens", "Basé sur output_tokens", delta_color="normal")
        df_eco = pd.DataFrame({"Métriques": ["Conso (kWh)", "Mots (Tokens)", "Paramètres (Taille)"], "Valeurs": [30, 85, 70]})
        fig_eco = px.bar(df_eco, x="Valeurs", y="Métriques", orientation='h', color="Valeurs", color_continuous_scale="Greens")
        fig_eco.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=130, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, font=dict(color="white"), yaxis=dict(showgrid=False))
        st.plotly_chart(fig_eco, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### 💬 Derniers retours utilisateurs")
        with st.chat_message("user", avatar="👍"):
            st.caption("Il y a 2 heures • *Patrimoine*")
            st.write("Très bonne connaissance des châteaux de la Loire, précis sur les dates.")
        with st.chat_message("user", avatar="👎"):
            st.caption("Il y a 5 heures • *Art Contemporain*")
            st.write("Un peu sec dans le ton et oublie de citer ses sources.")