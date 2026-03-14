import polars as pl
import os
import streamlit as st
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import numpy as np
import requests

@st.cache_data
def load_data():
    path_conv = "data/cleaned/conv.parquet"
    path_votes = "data/cleaned/vot.parquet"
    path_react = "data/cleaned/react.parquet"
    
    if not all(os.path.exists(p) for p in [path_conv, path_votes, path_react]):
        return None, None, None, {}

    df_conv = pl.read_parquet(path_conv)
    df_votes = pl.read_parquet(path_votes)
    df_react = pl.read_parquet(path_react)
    
    m_conv = pl.concat([
        df_conv.select([pl.col("base_model_a").alias("family"), pl.col("version_a").alias("version")]),
        df_conv.select([pl.col("base_model_b").alias("family"), pl.col("version_b").alias("version")])
    ])
    
    all_models = m_conv.unique().sort("family")

    structure = {}
    for row in all_models.iter_rows(named=True):
        fam = row['family']
        ver = row['version']
        if fam not in structure: 
            structure[fam] = []
        if ver and str(ver).strip() != "": 
            if ver not in structure[fam]:
                structure[fam].append(ver)

    return df_conv, df_votes, df_react, structure

@st.cache_data
def get_home_kpis(df, model_structure):
    if df is None:
        return 0, 0
    return df.height, len(model_structure.keys())

@st.cache_data(ttl=86400)
def get_mod_info():
    url = "https://openrouter.ai/api/v1/models"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        return data
    else:
        return None
    

def nbtotalconv(df, model, version):
    if model is None or df is None:
        return 0
    
    if version == "Tous":
        cond = (pl.col("base_model_a") == model) | (pl.col("base_model_b") == model)
    else:
        cond = ((pl.col("base_model_a") == model) & (pl.col("version_a") == version)) | \
               ((pl.col("base_model_b") == model) & (pl.col("version_b") == version))
    
    return df.filter(cond).height

def audience(df, model, version):
    if model is None or df is None:
        return 0
    
    if version == "Tous":
        cond = (pl.col("base_model_a") == model) | (pl.col("base_model_b") == model)
    else:
        cond = ((pl.col("base_model_a") == model) & (pl.col("version_a") == version)) | \
               ((pl.col("base_model_b") == model) & (pl.col("version_b") == version))
    
    return df.filter(cond).select("visitor_id").unique().height

def winrate(df, model, version):
    if model is None or df is None:
        return None

    if version == "Tous":
        cond = (pl.col("base_model_a") == model) | (pl.col("base_model_b") == model)
    else:
        cond = ((pl.col("base_model_a") == model) & (pl.col("version_a") == version)) | \
               ((pl.col("base_model_b") == model) & (pl.col("version_b") == version))
            
    subset = df.filter(cond)
    total = subset.height

    if total == 0:
        return None
    
    nul = subset.filter(pl.col("both_equal") == True).height
    win = subset.filter((pl.col("chosen_base_model") == model) & (pl.col("both_equal") == False)).height

    winratio = (win + (nul * 0.5)) / total
    return round(winratio*100, 2)


def ranking(df, x, listmodel):

    if listmodel is None or df is None:
        return None
    
    rank = {}
    level = 1
    for model in listmodel:
        score = winrate(df, model, "Tous")
        if score is not None:
            rank[model] = score

    rank = dict(sorted(rank.items(), key=lambda item: item[1], reverse=True))
    
    for model in rank.keys():
        rank[model] = level
        level += 1

    return f"{rank[x] if x in rank else None } / {len(rank)}"
        

def satisfaction(df, model, version):
    if model is None or df is None:
        return None
    
    cond = pl.col("model") == model
    if version != "Tous":
        cond = cond & (pl.col("version") == version)
    
    subset = df.filter(cond)
    if subset.height == 0:
        return None
        
    satisfaction_moy = subset.select(pl.col("liked")).mean().item()
    return f"{round(satisfaction_moy*100, 2)}%" if satisfaction_moy is not None else None

def nbreactrow(df, model, version):
    if model is None or df is None:
        return "0 réactions"
    
    cond = pl.col("model") == model
    if version != "Tous":
        cond = cond & (pl.col("version") == version)
        
    nbligne = df.filter(cond).height
    return f"Calculé sur {nbligne} réactions"




def categories_keyword(df, model, version):
    if model is None or df is None:
        return None

    if version == "Tous":
        cond = (pl.col("base_model_a") == model) | (pl.col("base_model_b") == model)
    else:
        cond = (
            ((pl.col("base_model_a") == model) & (pl.col("version_a") == version)) |
            ((pl.col("base_model_b") == model) & (pl.col("version_b") == version))
        )
    
    subset = df.filter(
        cond & pl.col("languages").list.contains("fr")
    )

    if subset.is_empty():
        return None
    
    df_res = (
        subset
        .explode("categories")
        .explode("keywords")
        .drop_nulls(["categories", "keywords"])
    )

    if df_res.is_empty():
        return None

    df_ready = (
        df_res
        .with_columns([
            pl.col("categories").str.to_lowercase(),
            pl.col("keywords").str.to_lowercase()
        ])
        .group_by(["categories", "keywords"])
        .len()
        .sort("len", descending=True)
        .head(50)
    )
    return df_ready



def plot_treemap(df, model, version):
    df_ready = categories_keyword(df, model, version)
    
    if df_ready is None or df_ready.is_empty():
        st.info("Aucune donnée disponible.")
        return

    top_cats = (
        df_ready.group_by("categories")
        .agg(pl.col("len").sum())
        .sort("len", descending=True)
        .head(5)
        .get_column("categories")
    )
    
    df_filtered = df_ready.filter(pl.col("categories").is_in(top_cats))

    fig = px.treemap(
        df_filtered.to_pandas(),
        path=["categories", "keywords"],
        values="len",
        color="categories",
        color_discrete_sequence=px.colors.qualitative.Vivid 
    )

    fig.update_traces(
        textinfo="label+value",
        marker=dict(line=dict(width=1, color='#0e1117')),
        textfont=dict(size=14, color="white")
    )

    fig.update_layout(
        hovermode=False,
        margin=dict(t=0, l=0, r=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=200
    )

    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})


def electric_conso_total(df, model, version):
    if df is None or model is None: return 0
    
    mask_a = (pl.col("base_model_a") == model)
    mask_b = (pl.col("base_model_b") == model)
    
    if version != "Tous":
        mask_a = mask_a & (pl.col("version_a") == version)
        mask_b = mask_b & (pl.col("version_b") == version)
    
    conso_a = df.filter(mask_a).select(pl.col("total_conv_a_kwh").sum()).item() or 0
    conso_b = df.filter(mask_b).select(pl.col("total_conv_b_kwh").sum()).item() or 0

    return round(conso_a + conso_b, 2)

def electric_conso_avg(df, model, version):
    if df is None or model is None: return 0.0
    
    if version == "Tous":
        cond = (pl.col("base_model_a") == model) | (pl.col("base_model_b") == model)
    else:
        cond = ((pl.col("base_model_a") == model) & (pl.col("version_a") == version)) | \
               ((pl.col("base_model_b") == model) & (pl.col("version_b") == version))
    
    subset = df.filter(cond)
    if subset.is_empty(): return 0.0
    
    conso_serie = subset.select(
        pl.when(pl.col("base_model_a") == model)
        .then(pl.col("total_conv_a_kwh"))
        .otherwise(pl.col("total_conv_b_kwh"))
        .alias("conso")
    )

    return round(conso_serie["conso"].mean(), 3)

def nb_tokens(df, model, version):
    if df is None or model is None: return 0
    
    mask_a = (pl.col("base_model_a") == model)
    mask_b = (pl.col("base_model_b") == model)
    
    if version != "Tous":
        mask_a = mask_a & (pl.col("version_a") == version)
        mask_b = mask_b & (pl.col("version_b") == version)
        
    tok_a = df.filter(mask_a).select(pl.col("total_conv_a_output_tokens").sum()).item() or 0
    tok_b = df.filter(mask_b).select(pl.col("total_conv_b_output_tokens").sum()).item() or 0
    
    return int(tok_a + tok_b)

def nb_tokens_avg(df, model, version):
    if df is None or model is None: return 0.0
    
    if version == "Tous":
        cond = (pl.col("base_model_a") == model) | (pl.col("base_model_b") == model)
    else:
        cond = ((pl.col("base_model_a") == model) & (pl.col("version_a") == version)) | \
               ((pl.col("base_model_b") == model) & (pl.col("version_b") == version))
        
    subset = df.filter(cond)
    if subset.is_empty(): return 0.0
    
    tokens_serie = subset.select(
        pl.when(pl.col("base_model_a") == model)
        .then(pl.col("total_conv_a_output_tokens"))
        .otherwise(pl.col("total_conv_b_output_tokens"))
        .alias("tokens")
    )
    
    return round(tokens_serie["tokens"].mean(), 3)


def carbon_footprint(df, model, version):
    moyenne_conso_france_kwh = 0.057
    conso_fr = electric_conso_total(df, model, version) * moyenne_conso_france_kwh
    return round(conso_fr, 2)


def cost_estimation(info, model, version):

    family = model.lower() if model else None
    vers = version.lower() if version else None

    family_match = [m for m in info["data"] if family in m['id'].lower()] if family else []
        
    if not family_match:
        return None
        
    if vers == "tous":
        if all(float(m["pricing"]["completion"]) == 0 for m in family_match):
            return "Gratuit"
        
        avg_out = sum(float(m["pricing"]["completion"]) for m in family_match) / len(family_match)
        return avg_out
        
    vers_match = [m for m in family_match if vers in m['id'].lower()]
    if not vers_match:
        return None
        
    if vers_match:
        return float(vers_match[0]["pricing"]["completion"])
        
    return None
        

def tokens_frequency_panel_graph(df, model, version):
    if df is None: return None
    
    m_a = (pl.col("base_model_a") == model)
    m_b = (pl.col("base_model_b") == model)
    if version != "Tous":
        m_a &= (pl.col("version_a") == version)
        m_b &= (pl.col("version_b") == version)

    df_a = df.filter(m_a).select([
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        pl.col("total_conv_a_output_tokens").alias("tokens")
    ])
    df_b = df.filter(m_b).select([
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        pl.col("total_conv_b_output_tokens").alias("tokens")
    ])

    monthly_sum = pl.concat([df_a, df_b]).group_by("month").agg(pl.col("tokens").sum())
    
    total_all_time = monthly_sum.select(pl.col("tokens").sum()).item()
    if total_all_time == 0: return None
    
    return monthly_sum.with_columns(
        (pl.col("tokens") / total_all_time * 100).alias("frequency")
    ).sort("month")
    

def panel_winrate_graph(df, model, version):
    if df is None: return None
    
    m_a = (pl.col("base_model_a") == model)
    m_b = (pl.col("base_model_b") == model)
    if version != "Tous":
        m_a &= (pl.col("version_a") == version)
        m_b &= (pl.col("version_b") == version)

    df_a = df.filter(m_a).select([
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        pl.when(pl.col("chosen_base_model") == model).then(1).otherwise(0).alias("win")
    ])
    df_b = df.filter(m_b).select([
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        pl.when(pl.col("chosen_base_model") == model).then(1).otherwise(0).alias("win")
    ])

    monthly_winrate = pl.concat([df_a, df_b]).group_by("month").agg(pl.col("win").mean() * 100)
    
    return monthly_winrate.sort("month")



def panel_winrate_graph(df, model, version):
    if df is None: return None
    
    m_a = (pl.col("base_model_a") == model)
    m_b = (pl.col("base_model_b") == model)
    if version != "Tous":
        m_a &= (pl.col("version_a") == version)
        m_b &= (pl.col("version_b") == version)

    score_expr = (pl.when(pl.col("both_equal") == True).then(0.5)
                  .when(pl.col("chosen_base_model") == model).then(1.0)
                  .otherwise(0.0).alias("score"))

    df_a = df.filter(m_a).select([
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        score_expr
    ])
    df_b = df.filter(m_b).select([
        pl.col("timestamp").dt.strftime("%Y-%m").alias("month"),
        score_expr
    ])

    return (pl.concat([df_a, df_b])
            .group_by("month")
            .agg((pl.col("score").mean() * 100).round(2).alias("winrate"))
            .sort("month"))



def plot_panel_graph(df, df2, model, version):
    df_freq = tokens_frequency_panel_graph(df, model, version)
    df_win = panel_winrate_graph(df2, model, version)
    
    if df_freq is None or df_freq.is_empty() or df_win is None or df_win.is_empty():
        return None


    merged = df_freq.join(df_win, on="month").to_pandas()


    fig = make_subplots(specs=[[{"secondary_y": True}]])


    fig.add_trace(
        go.Scatter(x=merged["month"], y=merged["frequency"], name="Fréquence d'utilsation", mode="lines+markers", line=dict(color="#636EFA")),
        secondary_y=False
    )


    fig.add_trace(
        go.Scatter(x=merged["month"], y=merged["winrate"], name="Winrate", mode="lines+markers", line=dict(color="#00CC96", dash="dot")),
        secondary_y=True
    )

    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'), margin=dict(t=10, l=10, r=10, b=10),
        hovermode="x unified"
    )


    fig.update_yaxes(title_text="Part de marché", ticksuffix="%", secondary_y=False)
    fig.update_yaxes(title_text="Winrate", ticksuffix="%", range=[0, 100], secondary_y=True)

    return fig