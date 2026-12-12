#!/bin/sh
# Create the student-repository D1 database once and keep its id in ~/.secrets/denwix-repo-d1.id
# (the Cloudflare token needs Account > D1 > Edit).
T=$(cat ~/.secrets/cloudflare.token); A=cbd6dc1b75e1f545e3d93b0abd329c6f
curl -s -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" \
  "https://api.cloudflare.com/client/v4/accounts/$A/d1/database" -d '{"name":"denwix-plg-repo"}' |
  python -c "import json,sys;j=json.load(sys.stdin);print(j['result']['uuid'] if j['success'] else j['errors'])" | tee /dev/stderr |
  grep -E '^[0-9a-f-]{36}$' > ~/.secrets/denwix-repo-d1.id
