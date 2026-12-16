#!/bin/bash
# Idempotent deploy, run at every boot (systemd) and by CI (via SSM send-command):
# pull latest main, fetch the Groq key from SSM Parameter Store, rebuild, restart app + Caddy.
set -euo pipefail
APP_DIR=/opt/txt-rag
PARAM_NAME="${PARAM_NAME:-/txt-rag/GROQ_API_KEY}"
cd "$APP_DIR"
git fetch --quiet --depth 1 origin main && git reset --hard --quiet origin/main

IMDS=http://169.254.169.254/latest
TOKEN=$(curl -sf -X PUT "$IMDS/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
md() { curl -sf -H "X-aws-ec2-metadata-token: $TOKEN" "$IMDS/meta-data/$1"; }
REGION=$(md placement/region)
PUBLIC_IP=$(md public-ipv4)
DOMAIN="${PUBLIC_IP//./-}.sslip.io"   # free wildcard DNS -> lets Caddy get a real HTTPS cert

# Secret goes into a root-only env file, never onto a command line.
install -d -m 700 /etc/txt-rag
umask 077
printf 'GROQ_API_KEY=%s\n' "$(aws ssm get-parameter --region "$REGION" --name "$PARAM_NAME" \
  --with-decryption --query Parameter.Value --output text)" > /etc/txt-rag/app.env

docker build -q -t txt-rag "$APP_DIR"
docker network inspect txt-rag >/dev/null 2>&1 || docker network create txt-rag
docker rm -f txt-rag caddy >/dev/null 2>&1 || true
docker run -d --name txt-rag --network txt-rag --restart unless-stopped --memory 700m \
  --env-file /etc/txt-rag/app.env txt-rag
docker run -d --name caddy --network txt-rag --restart unless-stopped -p 80:80 -p 443:443 \
  -e DOMAIN="$DOMAIN" -v "$APP_DIR/deploy/ec2/Caddyfile:/etc/caddy/Caddyfile:ro" \
  -v caddy_data:/data caddy:2
docker image prune -f >/dev/null
echo "Deployed $(git rev-parse --short HEAD): https://$DOMAIN  (or http://$PUBLIC_IP)"
