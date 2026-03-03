import polars as pl
import os
import plotly.express as px


script_dir = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(script_dir, 'react.parquet')

try:
    df = pl.read_parquet(input_path)
    print("Fichier chargé avec succès !")
except FileNotFoundError:
    print(f"ERREUR : Fichier introuvable à {input_path}")
    exit()


satisfaction_cols = [col for col in df.columns if df[col].dtype == pl.Boolean]


df_a = df.select([
    (pl.col("base_model_a") + " (" + pl.col("version_a") + ")").alias("full_model"),
    *satisfaction_cols
])

df_b = df.select([
    (pl.col("base_model_b") + " (" + pl.col("version_b") + ")").alias("full_model"),
    *satisfaction_cols
])


df_long = pl.concat([df_a, df_b])


stats_version = (
    df_long.group_by("full_model")
    .agg([
        pl.count("full_model").alias("nb_reponses"),
        *[ (pl.col(c).cast(pl.Int8).mean() * 100).round(1).alias(f"%_{c}") 
           for c in satisfaction_cols ]
    ])
)

metric_cols = [f"%_{c}" for c in satisfaction_cols]
stats_version = stats_version.with_columns(
    pl.sum_horizontal(metric_cols).truediv(len(metric_cols)).round(1).alias("score_global_satisfaction")
).filter(
    pl.col("nb_reponses") > 5  
).sort("score_global_satisfaction", descending=True)

print(stats_version)
