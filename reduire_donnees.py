import polars as pl
import os

MAX_ROWS = 15000
# On ajoute le dossier bias_analysis à la liste !
dossiers = ["data", "data/cleaned", "data/bias_analysis"]

for dossier in dossiers:
    if not os.path.exists(dossier):
        continue
        
    for fichier in os.listdir(dossier):
        chemin = os.path.join(dossier, fichier)
        
        # 1. Les fichiers Parquet
        if fichier.endswith(".parquet"):
            print(f"⏳ Traitement de {fichier}...")
            df = pl.read_parquet(chemin)
            if len(df) > MAX_ROWS:
                df.sample(n=MAX_ROWS, seed=42).write_parquet(chemin)
                print(f"✅ {fichier} réduit.")
                
        # 2. Le fichier Joconde (CSV avec séparateur |)
        elif fichier == "joconde.csv":
            print(f"⏳ Traitement de {fichier}...")
            df = pl.read_csv(chemin, separator="|", infer_schema_length=0, ignore_errors=True, encoding="utf8")
            if len(df) > MAX_ROWS:
                df.sample(n=MAX_ROWS, seed=42).write_csv(chemin, separator="|")
                print(f"✅ {fichier} réduit.")
                
        # 3. Le fichier Basilic/Lieux culturels (CSV avec séparateur ;)
        elif fichier == "base-des-lieux-et-des-equipements-culturels.csv":
            print(f"⏳ Traitement de {fichier}...")
            df = pl.read_csv(chemin, separator=";", infer_schema_length=0, ignore_errors=True)
            if len(df) > MAX_ROWS:
                df.sample(n=MAX_ROWS, seed=42).write_csv(chemin, separator=";")
                print(f"✅ {fichier} réduit.")

print("🎉 Échantillonnage TOTAL terminé avec succès !")