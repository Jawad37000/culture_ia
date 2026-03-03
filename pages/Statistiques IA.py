import streamlit as st
import plotly.express as px
from data.data_manager import load_data, get_model_origin, get_mock_usage_data, calculate_satisfaction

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

df_global, model_structure = load_data()
df_sat = calculate_satisfaction()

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

sat_score = "N/A"
if df_sat is not None:
    filt = df_sat.filter(pl.col("family") == selected_family)
    if selected_version != "Tous":
        filt = filt.filter(pl.col("version") == selected_version)
    if len(filt) > 0:
        sat_score = f"{filt['score_global'].mean():.1f}%"

st.title(selected_family)
origin_flag, origin_type = get_model_origin(selected_family)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Version / Taille", selected_version, None)
kpi2.metric("Origine", origin_flag, origin_type)
kpi3.metric("Classement Culturel", "-", None)
kpi4.metric("Satisfaction", sat_score, None)

st.markdown("<br>", unsafe_allow_html=True)
col_left, col_right = st.columns([1.2, 1])
df_usages, df_eco = get_mock_usage_data()

with col_left:
    with st.container(border=True):
        st.markdown("#### 🎨 Répartition des Usages Culturels")
        fig = px.pie(df_usages, values='Proportion', names='Catégories', hole=0.6, color_discrete_sequence=px.colors.sequential.Teal)
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=220, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
        st.plotly_chart(fig, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### ✨ Profil Créatif & Engagement")
        eng1, eng2, eng3 = st.columns(3)
        eng1.metric("Tours de parole", "-", None)
        eng2.metric("Taux de Pouces 👍", "-", None)
        eng3.metric("Commentaires", "-", None)
        st.markdown("<div class='badge-container'><span class='badge-util'>🎯 Utilité</span><span class='badge-crea'>✨ Créativité</span><span class='badge-clar'>📖 Clarté</span><span class='badge-warn'>⚠️ Consignes</span></div>", unsafe_allow_html=True)

with col_right:
    with st.container(border=True):
        st.markdown("#### 🌱 Empreinte & Frugalité")
        eco1, eco2 = st.columns(2)
        eco1.metric("Conso. Électrique", "-", None)
        eco2.metric("Volume généré", "-", None)
        fig_eco = px.bar(df_eco, x="Valeurs", y="Métriques", orientation='h', color="Valeurs", color_continuous_scale="Greens")
        fig_eco.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=130, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, font=dict(color="white"), yaxis=dict(showgrid=False))
        st.plotly_chart(fig_eco, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### 💬 Derniers retours utilisateurs")
        st.chat_message("user", avatar="💬").write("En attente de données...")