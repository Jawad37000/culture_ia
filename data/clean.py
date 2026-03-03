import polars as pl
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(script_dir, 'reactions.parquet')

df = pl.read_parquet(input_path)


df = df.drop(['conversation_a', 'conversation_b', "system_prompt", 
              "question_id", "comment", "refers_to_conv_id", 
              'response_content', 'question_content', "timestamp", "msg_index", "opening_msg", 
              "conv_turns", "session_hash", "msg_rank"])

columns_to_keep = [col for col in df.columns if 'id' not in col or col == 'id']
df = df.select(columns_to_keep)

modeles = pl.concat([df["model_a_name"], df["model_b_name"]]).unique().sort()
print(modeles.to_list())

params_regex = r"(?i)\b(" \
    r"v?\d+(\.\d+)*|" \
    r"\d+[bB]|" \
    r"\d+x\d+[bB]|" \
    r"\d{4}|" \
    r"scout|maverick|thinking|oss|fast|beta|preview|sonnet|haiku|pro|flash|mini|nano|instruct|chat|dpo|medium|small|large|nemo|saba|coder|max|distill|nemotron|expanse|q[0-9]+" \
    r")\b"

df = df.with_columns([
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

output_dir = os.path.join(script_dir, 'cleaned')
os.makedirs(output_dir, exist_ok=True)
save_path = os.path.join(output_dir, 'react.parquet')
df.write_parquet(save_path)