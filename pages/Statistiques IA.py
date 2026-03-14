import streamlit as st
import plotly.express as px
import polars as pl
from Accueil import df_conv, df_votes, df_react, model_structure, modinfo
from data.data_manager import nbtotalconv, nbreactrow, satisfaction, audience, winrate, ranking, plot_treemap, electric_conso_total,\
                              electric_conso_avg, nb_tokens, nb_tokens_avg, carbon_footprint, cost_estimation, plot_panel_graph

st.set_page_config(page_title="Cockpit IA Culturelles", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 95%; }
    div[data-testid="stMetric"] { background-color: #1A1C24; padding: 15px 20px; border-radius: 12px; border: 1px solid #2B2D3A; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    div[data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 600 !important; }
    [data-testid="stSidebar"] { background-color: #12141A; border-right: 1px solid #2B2D3A; }
    h1 { margin-bottom: 0.5rem !important; }
    h3, h4 { color: #E2E8F0; font-weight: 500 !important; font-size: 1.2rem !important; margin-bottom: 1rem !important; }
    hr { margin-top: 1rem; margin-bottom: 2rem; border-color: #2B2D3A; }
    .badge-container { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 20px; margin-bottom: 10px; }
    .badge-util { background-color: rgba(52, 211, 153, 0.15); color: #34d399; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(52, 211, 153, 0.3); }
    .badge-crea { background-color: rgba(167, 139, 250, 0.15); color: #a78bfa; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(167, 139, 250, 0.3); }
    .badge-clar { background-color: rgba(96, 165, 250, 0.15); color: #60a5fa; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(96, 165, 250, 0.3); }
    .badge-warn { background-color: rgba(251, 191, 36, 0.15); color: #fbbf24; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; border: 1px solid rgba(251, 191, 36, 0.3); }
    .rank-highlight { color: #A78BFA; font-weight: 600; }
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

rang_actuel = ranking(df_votes, selected_family, model_structure)
st.markdown(f"<h1>{selected_family} <span style='font-size: 1.5rem; color: #94A3B8; font-weight: 400;'>| Classement : <span class='rank-highlight'>{rang_actuel}</span></span></h1>", unsafe_allow_html=True)

if rang_actuel and "/" in str(rang_actuel):
    try:
        pos, total = map(int, str(rang_actuel).split("/"))
        st.progress((total - pos + 1) / total)
    except:
        st.divider()
else:
    st.divider()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("📌 Version / Taille", selected_version)
kpi2.metric("💬 Conversations", nbtotalconv(df_conv, selected_family, selected_version), help=f"Basé sur {audience(df_conv, selected_family, selected_version)} utilisateurs différents")
kpi3.metric("🏆 Taux de victoire", f"{winrate(df_votes, selected_family, selected_version)}%", help=f"Basé sur {nbtotalconv(df_votes, selected_family, selected_version)} votes")
kpi4.metric("⭐ Satisfaction", satisfaction(df_react, selected_family, selected_version), help=nbreactrow(df_react, selected_family, selected_version))

st.markdown("<br>", unsafe_allow_html=True)
col_left, col_right = st.columns([1.2, 1], gap="large")

with col_left:
    with st.container(border=True):
        st.markdown("#### 🎨 Répartition des 5 premières catégories les plus consultées ")
        plot_treemap(df_conv, selected_family, selected_version)

    with st.container(border=True):
        st.markdown("#### ✨ Profil Créatif & Engagement")
        eng1, eng2, eng3 = st.columns(3)
        eng1.metric("Tours de parole", "N/A")
        eng2.metric("Taux de Pouces 👍", "N/A")
        eng3.metric("Commentaires", "N/A")
        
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
        st.markdown("#### 🌱 Consommation")
        
        
        eco1, eco2 = st.columns(2)
        eco1.metric("Conso. Total", f"{electric_conso_total(df_conv, selected_family, selected_version)} kWh", help=f"En moyenne {electric_conso_avg(df_conv, selected_family, selected_version)} kWh par conversation")

        total_tokens = nb_tokens(df_conv, selected_family, selected_version)
        avg_tokens = nb_tokens_avg(df_conv, selected_family, selected_version)
        
        eco2.metric("Tokken", total_tokens, help=f"En moyenne {avg_tokens} tokken par conversation")


        eco3, eco4 = st.columns(2)


        eco3.metric("Empreinte CO2", f"{carbon_footprint(df_conv, selected_family, selected_version)} kg CO2e", help=f"En moyenne {round(carbon_footprint(df_conv, selected_family, selected_version) / nbtotalconv(df_conv, selected_family, selected_version)*1000, 3)} g CO2e par conversation")
        
        
        total_cost = "N/A" if cost_estimation(modinfo, selected_family, selected_version) is None else f"{round(cost_estimation(modinfo, selected_family, selected_version) * total_tokens, 2)}$"

        ver_txt = f"{selected_version}" if selected_version != "Tous" else "toutes versions"

        help_cost = f"Prix pour un tokken {selected_family} {ver_txt}: {round(cost_estimation(modinfo, selected_family, selected_version), 5)}$" if cost_estimation(modinfo, selected_family, selected_version) is not None else ""

        eco4.metric("Coût estimé", total_cost, help=help_cost)



    with st.container(border=True):
        st.markdown("#### 📊 Évolution")
        fig = plot_panel_graph(df_conv, df_votes, selected_family, selected_version)
        if fig:
            st.plotly_chart(fig, width='stretch')
        else:
            st.markdown("<div style='padding:20px;text-align:center;color:#64748B;background-color:#12141A;border-radius:8px;'><i>Vide</i></div>", unsafe_allow_html=True)