#!/bin/bash
# EC2 first-boot setup (Amazon Linux 2023). Installs Docker, clones the repo and
# registers a boot-time service that (re)deploys the app. No SSH needed: use SSM.
set -euxo pipefail
REPO_URL="__REPO_URL__"
APP_DIR=/opt/txt-rag

# 1 GB swap: t3.micro has 1 GB RAM and docker builds can spike.
if [ ! -f /swapfile ]; then
  dd if=/dev/zero of=/swapfile bs=1M count=1024
  chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile swap swap defaults 0 0' >> /etc/fstab
fi

dnf install -y docker git
systemctl enable --now docker
[ -d "$APP_DIR/.git" ] || git clone --depth 1 "$REPO_URL" "$APP_DIR"

cp "$APP_DIR/deploy/ec2/txt-rag.service" /etc/systemd/system/txt-rag.service
systemctl daemon-reload
systemctl enable --now txt-rag.service
