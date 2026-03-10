import polars as pl
import os
import streamlit as st

# Partie Accueil

@st.cache_data
def load_data():
    path_conv = "data/cleaned/conv.parquet"
    path_react = "data/cleaned/react.parquet"
    
    if not os.path.exists(path_conv):
        return None, {}

    df_conv = pl.read_parquet(path_conv)
    
    m_conv_a = df_conv.select([pl.col("base_model_a").alias("family"), pl.col("version_a").alias("version")])
    m_conv_b = df_conv.select([pl.col("base_model_b").alias("family"), pl.col("version_b").alias("version")])
    
    all_list = [m_conv_a, m_conv_b]

    if os.path.exists(path_react):
        df_react = pl.read_parquet(path_react)
        m_react = df_react.select([pl.col("model").alias("family"), pl.col("version").alias("version")])
        all_list.append(m_react)

    all_models = pl.concat(all_list).unique().sort("family")

    structure = {}
    for row in all_models.iter_rows(named=True):
        fam = row['family']
        ver = row['version']
        if fam not in structure: 
            structure[fam] = []
        if ver and str(ver).strip() != "": 
            if ver not in structure[fam]:
                structure[fam].append(ver)

    return df_conv, df_react, structure

@st.cache_data
def get_home_kpis(df, model_structure):
    if df is None:
        return 0, 0
    return df.height, len(model_structure.keys())

# Partie Statistiques IA

def nbtotalconv(df, model, version):
    if model not in df.get_column("base_model_a") and model not in df.get_column("base_model_b") or model == None:
        return None
    
    if version not in df.get_column("version_a") and version not in df.get_column("version_b") and version != "Tous":
        return None
    
    if version == "Tous":
        count_a = df.filter(pl.col("base_model_a") == model).height
        count_b = df.filter(pl.col("base_model_b") == model).height
        total_count = count_a + count_b
        return total_count
    else:
        count_a = df.filter((pl.col("base_model_a") == model) & (pl.col("version_a") == version)).height
        count_b = df.filter((pl.col("base_model_b") == model) & (pl.col("version_b") == version)).height
        total_count = count_a + count_b
        return total_count
    

def nbreactrow(df, model, version):
    if model not in df.get_column("model") or model == None:
        return None
    if version not in df.get_column("version") and version != "Tous":
        return None
    if version == "Tous":
        nbligne = df.filter(pl.col("model") == model).height
        return f"Calculé sur {nbligne} réactions" 
    else:
        nbligne = df.filter((pl.col("model") == model) & (pl.col("version") == version)).height
        return f"Calculé sur {nbligne} réactions"
    

def satisfaction(df, model, version):
    if model not in df.get_column("model") or model == None:
        return None
    
    if version not in df.get_column("version") and version != "Tous":
        return None
    
    if version == "Tous":
        subset = df.filter(pl.col("model") == model)
        satisfaction_moy = subset.select(pl.col("liked")).mean().item()
        return f"{round(satisfaction_moy*100,2) if satisfaction_moy is not None else None}%"
    
    else:
        subset = df.filter((pl.col("model") == model) & (pl.col("version") == version))
        satisfaction_moy = subset.select(pl.col("liked")).mean().item()
        return f"{round(satisfaction_moy*100,2) if satisfaction_moy is not None else None}%"
