import polars as pl
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(script_dir, 'conversations.parquet')

df = pl.read_parquet(input_path)

bad_exact_matches = [
    "none", 
    "w1yz2kxp7d2u4nxrw3x444c2otumic64ysqfi37", 
    "wnnzokjptdouqnjri3j4q4y2atgm4cs4kscf53u"
]

df = df.filter(
    ~pl.col("model_a_name").str.starts_with("javascript") & 
    ~pl.col("model_a_name").str.starts_with("'") & 
    ~pl.col("model_a_name").str.starts_with("<") & 
    ~pl.col("model_a_name").is_in(bad_exact_matches) &
    ~pl.col("model_b_name").str.starts_with("javascript") & 
    ~pl.col("model_b_name").str.starts_with("'") & 
    ~pl.col("model_b_name").str.starts_with("<") & 
    ~pl.col("model_b_name").is_in(bad_exact_matches)
)

columns_to_remove = [
    "conversation_a", "conversation_b", "conversation_pair_id",
    "conv_a_id", "conv_b_id", "session_hash", "model_pair_name",
    "custom_models_selection"
]

existing_cols = [c for c in columns_to_remove if c in df.columns]
df = df.drop(existing_cols)

params_regex = r"(?i)\b(scout|maverick|thinking|oss|fast|beta|preview|sonnet|haiku|pro|flash|mini|nano|instruct|chat|dpo|medium|small|large|nemo|saba|coder|max|distill|nemotron|expanse|q[0-9]+|[0-9]+[bB]|[0-9]+x[0-9]+[bB]|[0-9]{4}-[0-9]{2}-[0-9]{2}|v[0-9\.]+|[0-9]{4})\b"

df = df.with_columns([
    pl.col("model_a_name").str.extract_all(params_regex).list.join("-").alias("version_a"),
    pl.col("model_b_name").str.extract_all(params_regex).list.join("-").alias("version_b")
])

df = df.with_columns([
    pl.col("model_a_name")
      .str.replace_all(params_regex, "")
      .str.replace_all(r"-+", "-")
      .str.replace_all(r"^-|-$", ""),
      
    pl.col("model_b_name")
      .str.replace_all(params_regex, "")
      .str.replace_all(r"-+", "-")
      .str.replace_all(r"^-|-$", "")
])

output_dir = os.path.join(script_dir, 'cleaned')
os.makedirs(output_dir, exist_ok=True)

save_path = os.path.join(output_dir, 'conv.parquet')
df.write_parquet(save_path)

