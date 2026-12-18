# usage: export OPENAI_API_KEY=... first, then: source env_config.sh
export HF_HOME="${HF_HOME:-/working/hf_cache}"
[ -n "$OPENAI_API_KEY" ] || echo "OPENAI_API_KEY is not set: the judge and create_ds need it"
pip install -r requirements.txt
