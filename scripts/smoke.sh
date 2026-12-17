#!/usr/bin/env bash
set -euo pipefail
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export API_URL=http://127.0.0.1:18181
id=$(docker run -d -e API_KEY -e PORT=8181 -p 127.0.0.1:18181:8181 "${1:-fraud:local}")
trap 'docker stop "$id" >/dev/null && docker rm "$id" >/dev/null' EXIT
for i in {1..60}; do
    if curl -fs "$API_URL/ready"; then break; fi
    sleep 1
done
docker exec "$id" python -c 'import os; assert os.getuid() != 0 and not os.path.exists(".env")'
python scripts/smoke.py
docker exec "$id" python -c 'import os; s=open("/proc/1/stat").read().split(); print("API CPU seconds including startup:",(int(s[13])+int(s[14]))/os.sysconf("SC_CLK_TCK"))'
docker exec "$id" grep VmHWM /proc/1/status
if docker logs "$id" 2>&1 | grep -E 'ERROR|Traceback|tx_abc123|123456789|Alice' >/dev/null; then
    echo "Unexpected error or transaction data in logs"
    exit 1
fi
