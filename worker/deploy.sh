#!/bin/sh
# Upload worker.js to Cloudflare. usage: sh deploy.sh [script-name]   (default denwix-plg-ai-dev; live = denwix-plg-ai)
NAME=${1:-denwix-plg-ai-dev}
T=$(cat ~/.secrets/cloudflare.token); A=cbd6dc1b75e1f545e3d93b0abd329c6f
cd "$(dirname "$0")"
# Student repository: D1 database id (created once with create-d1.sh); without it the /repo/ endpoints answer "repository off".
D1=$(cat ~/.secrets/denwix-repo-d1.id 2>/dev/null)
B='{"type":"ai","name":"AI"}'
# Training-data generator key (/gen); dev worker only, never needed on the live one.
GK=$(cat ~/.secrets/denwix-gen.key 2>/dev/null)
[ -n "$GK" ] && [ "$NAME" != denwix-plg-ai ] && B="$B"',{"type":"secret_text","name":"GEN_KEY","text":"'"$GK"'"}'
[ -n "$D1" ] && B="$B"',{"type":"d1","name":"REPO","id":"'"$D1"'"}'
curl -s -X PUT -H "Authorization: Bearer $T" "https://api.cloudflare.com/client/v4/accounts/$A/workers/scripts/$NAME" \
  -F 'metadata={"main_module":"worker.js","compatibility_date":"2026-11-01","bindings":['"$B"']};type=application/json' \
  -F "worker.js=@worker.js;type=application/javascript+module" | python -c "import json,sys;j=json.load(sys.stdin);print('ok' if j['success'] else j['errors'])"
curl -s -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" "https://api.cloudflare.com/client/v4/accounts/$A/workers/scripts/$NAME/subdomain" -d '{"enabled":true}' >/dev/null
