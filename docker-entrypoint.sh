#!/bin/sh
# Generate Streamlit secrets from environment variables (never baked into
# the image). Only variables that are actually set are written.
set -eu
mkdir -p "$HOME/.streamlit"
SECRETS="$HOME/.streamlit/secrets.toml"
: > "$SECRETS"
for var in SENSENOVA_API_KEY SUPABASE_URL SUPABASE_KEY; do
    eval "val=\${$var:-}"
    if [ -n "$val" ]; then
        # escape backslashes and double quotes for TOML basic strings
        esc=$(printf '%s' "$val" | sed 's/\\/\\\\/g; s/"/\\"/g')
        printf '%s = "%s"\n' "$var" "$esc" >> "$SECRETS"
    fi
done
chmod 600 "$SECRETS"
exec "$@"
