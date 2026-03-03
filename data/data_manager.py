import polars as pl
import os
import pandas as pd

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

def get_model_origin(family_name):
    fam_lower = family_name.lower()
    if any(x in fam_lower for x in ["mistral", "chocolatine", "camembert", "croissant", "vigogne"]):
        return "France 🇫🇷", "Souverain"
    elif any(x in fam_lower for x in ["gpt", "llama", "claude", "gemini", "gemma"]):
        return "États-Unis 🇺🇸", "Propriétaire"
    elif any(x in fam_lower for x in ["qwen", "yi", "deepseek"]):
        return "Chine 🇨🇳", "Propriétaire"
    return "International 🌍", "Open Source"

def get_mock_usage_data():
    df_usages = pd.DataFrame({"Catégories": ["Patrimoine", "Spectacles", "Arts", "Linguistique"], "Proportion": [45, 20, 15, 20]})
    df_eco = pd.DataFrame({"Métriques": ["Conso (kWh)", "Mots (Tokens)", "Paramètres (Taille)"], "Valeurs": [30, 85, 70]})
    return df_usages, df_eco