import polars as pl
import os


script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, 'cleaned')
os.makedirs(output_dir, exist_ok=True)


params_regex = (
    r"(?i)\b("
    r"v?\d+(\.\d+)*|"
    r"\d+[bB]|"
    r"\d+x\d+[bB]|"
    r"\d{4}-\d{2}-\d{2}|"
    r"\d{4}|"
    r"scout|maverick|thinking|oss|fast|beta|preview|sonnet|haiku|pro|flash|mini|nano|"
    r"instruct|chat|dpo|medium|small|large|nemo|saba|coder|max|distill|nemotron|expanse|q[0-9]+"
    r")\b"
)

def apply_model_cleaning(df):
    return df.with_columns([
        pl.col("model_a_name").str.extract_all(params_regex).list.join("-").alias("version_a"),
        pl.col("model_b_name").str.extract_all(params_regex).list.join("-").alias("version_b"),
        pl.col("model_a_name")
            .str.replace_all(params_regex, "")
            .str.replace_all(r"-+", "-")
            .str.strip_chars("-")
            .alias("base_model_a"),
        pl.col("model_b_name")
            .str.replace_all(params_regex, "")
            .str.replace_all(r"-+", "-")
            .str.strip_chars("-")
            .alias("base_model_b")
    ])


print("Traitement de reactions.parquet...")
path_react_in = os.path.join(script_dir, 'reactions.parquet')

if os.path.exists(path_react_in):
    df_react = pl.read_parquet(path_react_in)
    
    drop_react = ["conversation_a", "conversation_b", "system_prompt", "question_id", 
                  "comment", "refers_to_conv_id", "response_content", "question_content", 
                  "timestamp", "msg_index", "opening_msg", "conv_turns", "session_hash", "msg_rank"]
    df_react = df_react.drop([c for c in drop_react if c in df_react.columns])
    
    df_react = df_react.select([col for col in df_react.columns if 'id' not in col or col == 'id'])
    
    df_react = apply_model_cleaning(df_react)
    
    df_react.write_parquet(os.path.join(output_dir, 'react.parquet'))
    print(f"-> Sauvegardé : {os.path.join(output_dir, 'react.parquet')}")
else:
    print("! Fichier reactions.parquet non trouvé.")

print("\nTraitement de conversations.parquet...")
path_conv_in = os.path.join(script_dir, 'conversations.parquet')

if os.path.exists(path_conv_in):
    df_conv = pl.read_parquet(path_conv_in)
    
    bad_matches = ["none", "w1yz2kxp7d2u4nxrw3x444c2otumic64ysqfi37", "wnnzokjptdouqnjri3j4q4y2atgm4cs4kscf53u"]
    df_conv = df_conv.filter(
        ~pl.col("model_a_name").str.starts_with("javascript") & 
        ~pl.col("model_a_name").str.starts_with("'") & 
        ~pl.col("model_a_name").str.starts_with("<") & 
        ~pl.col("model_a_name").is_in(bad_matches) &
        ~pl.col("model_b_name").str.starts_with("javascript") & 
        ~pl.col("model_b_name").str.starts_with("'") & 
        ~pl.col("model_b_name").str.starts_with("<") & 
        ~pl.col("model_b_name").is_in(bad_matches)
    )
    
    drop_conv = ["conversation_a", "conversation_b", "conversation_pair_id", 
                 "conv_a_id", "conv_b_id", "session_hash", "model_pair_name", "custom_models_selection"]
    df_conv = df_conv.drop([c for c in drop_conv if c in df_conv.columns])
    
    df_conv = apply_model_cleaning(df_conv)
    
    df_conv.write_parquet(os.path.join(output_dir, 'conv.parquet'))
    print(f"-> Sauvegardé : {os.path.join(output_dir, 'conv.parquet')}")
else:
    print("! Fichier conversations.parquet non trouvé.")

print("\nOpération terminée. Tes fichiers sont prêts dans le dossier 'cleaned' !")