import streamlit as st
import polars as pl
import os

st.set_page_config(page_title="IA Culturelles - Accueil", layout="wide")

@st.cache_data
def load_kpis():
    file_path = "data/cleaned/conv.parquet"
    
    if not os.path.exists(file_path):
        return 0, 0

    df = pl.read_parquet(file_path)
    
    total_convs = df.height 
    
    n_models = pl.concat([
        df["model_a_name"], 
        df["model_b_name"]
    ]).n_unique()
    
    return total_convs, n_models

total_conversations, total_models = load_kpis()

st.markdown("""
    <style>
        [data-testid="stSidebar"] {
            background-color: #1a1c23;
        }
        [data-testid="stSidebarNav"]::before {
            content: "📊 IA STATS";
            margin-left: 20px;
            margin-top: 20px;
            font-size: 30px;
            font-weight: bold;
            color: #3b82f6;
        }
        [data-testid="stSidebarNav"] ul {
            padding-top: 20px;
        }
        [data-testid="stMetric"] {
            background-color: #1a1c23;
            border: 1px solid #2d3139;
            padding: 15px;
            border-radius: 10px;
        }
        div[data-testid="stMetric"] > label {
            color: #94a3b8;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🎨 Bienvenue sur le Dashboard des IA Culturelles")

st.markdown("""
### Saison 4 - Open Data University
Ce projet analyse les données de la plateforme **Compar:IA** pour le Ministère de la Culture.

**Utilisez le menu à gauche pour naviguer vers les pages d'analyse.**
Cette page présente une vue d'ensemble des données traitées.
""")

col1, col2, col3 = st.columns(3)
col1.metric("Total Conversations", f"{total_conversations:,}".replace(",", " "))
col2.metric("Familles de modèles", total_models)
col3.metric("Fichiers traités", "2 Go")

st.markdown("""
### Objectifs du projet
1. **Analyse de biais :** Identifier les biais culturels et linguistiques dans les réponses des IA.
2. **Statistiques IA :** Fournir des statistiques descriptives et une estimation de l'empreinte carbone de chaque modèle.

Nous voulons permettre au Ministère de la Culture ainsi que les particuliers de mieux comprendre les performances et les impacts des IA culturelles, afin d'orienter les politiques publiques et les choix technologiques.

### Méthodologie

- **Données :** Nous avons utilisé les données de conversations et de fichiers de la plateforme Compar:IA, en les nettoyant et en les structurant pour l'analyse.
- **Analyse de biais :** Nous avons appliqué des techniques d'analyse de texte pour identifier les biais culturels et linguistiques, en comparant les réponses des IA à des références culturelles et linguistiques.
- **Statistiques IA :** Nous avons calculé des statistiques descriptives pour chaque modèle, ainsi qu'une estimation de leur empreinte carbone basée sur la taille du modèle et le nombre de paramètres.
""")