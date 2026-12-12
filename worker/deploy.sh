#!/bin/sh
# Upload worker.js to Cloudflare. usage: sh deploy.sh [script-name]   (default denwix-plg-ai-dev; live = denwix-plg-ai)
NAME=${1:-denwix-plg-ai-dev}
T=$(cat ~/.secrets/cloudflare.token); A=cbd6dc1b75e1f545e3d93b0abd329c6f
cd "$(dirname "$0")"
curl -s -X PUT -H "Authorization: Bearer $T" "https://api.cloudflare.com/client/v4/accounts/$A/workers/scripts/$NAME" \
  -F 'metadata={"main_module":"worker.js","compatibility_date":"2026-11-01","bindings":[{"type":"ai","name":"AI"}]};type=application/json' \
  -F "worker.js=@worker.js;type=application/javascript+module" | python -c "import json,sys;j=json.load(sys.stdin);print('ok' if j['success'] else j['errors'])"
curl -s -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" "https://api.cloudflare.com/client/v4/accounts/$A/workers/scripts/$NAME/subdomain" -d '{"enabled":true}' >/dev/null
