import polars as pl
import os
import pandas as pd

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
        m_react_a = df_react.select([pl.col("base_model_a").alias("family"), pl.col("version_a").alias("version")])
        m_react_b = df_react.select([pl.col("base_model_b").alias("family"), pl.col("version_b").alias("version")])
        all_list.extend([m_react_a, m_react_b])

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

    return df_conv, structure

def load_data_and_satisfaction(input_file, min_reponses=5):
    if not os.path.exists(input_file):
        print(f"ERREUR : Fichier introuvable à {input_file}")
        return None, {}

    df = pl.read_parquet(input_file)
    satisfaction_cols = [col for col in df.columns if df[col].dtype == pl.Boolean]
    models_a = df.select([pl.col("base_model_a").alias("fam"), pl.col("version_a").alias("ver")])
    models_b = df.select([pl.col("base_model_b").alias("fam"), pl.col("version_b").alias("ver")])
    
    unique_models = pl.concat([models_a, models_b]).unique().drop_nulls().sort(["fam", "ver"])
    
    structure = {}
    for row in unique_models.iter_rows(named=True):
        fam = row['fam']
        ver = str(row['ver']).strip()
        if fam not in structure:
            structure[fam] = []
        if ver != "":
            structure[fam].append(ver)

    def prepare_side(side):
        return df.select([
            (pl.col(f"base_model_{side}") + " (" + pl.col(f"version_{side}") + ")").alias("full_model"),
            *satisfaction_cols
        ])

    df_long = pl.concat([prepare_side("a"), prepare_side("b")])

    stats = (
        df_long.group_by("full_model")
        .agg([
            pl.len().alias("nb_reponses"),
            *[ (pl.col(c).cast(pl.Int8).mean() * 100).round(1).alias(f"%_{c}") 
               for c in satisfaction_cols ]
        ])
    )

    metric_cols = [f"%_{c}" for c in satisfaction_cols]
    if metric_cols:
        stats = (
            stats.with_columns(
                pl.sum_horizontal(metric_cols).truediv(len(metric_cols)).round(1).alias("score_global")
            )
            .filter(pl.col("nb_reponses") >= min_reponses)
            .sort("score_global", descending=True)
        )

    return stats, structure


