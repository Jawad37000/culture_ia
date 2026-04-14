import polars as pl
import os

# On fixe une limite de 15 000 lignes (garantit des fichiers de moins de 50 Mo)
MAX_ROWS = 15000

dossiers = ["data", "data/cleaned"]

for dossier in dossiers:
    if not os.path.exists(dossier):
        continue
        
    for fichier in os.listdir(dossier):
        # On cible uniquement les gros fichiers Parquet
        if fichier.endswith(".parquet"):
            chemin = os.path.join(dossier, fichier)
            print(f"⏳ Traitement de {fichier}...")
            
            df = pl.read_parquet(chemin)
            
            if len(df) > MAX_ROWS:
                # On tire un échantillon aléatoire (seed=42 pour avoir le même à chaque fois)
                df_reduit = df.sample(n=MAX_ROWS, seed=42)
                df_reduit.write_parquet(chemin)
                print(f"✅ {fichier} réduit : {len(df)} -> {MAX_ROWS} lignes.")
            else:
                print(f"✨ {fichier} est déjà assez petit ({len(df)} lignes).")

print("🎉 Échantillonnage terminé avec succès !")