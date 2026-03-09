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


