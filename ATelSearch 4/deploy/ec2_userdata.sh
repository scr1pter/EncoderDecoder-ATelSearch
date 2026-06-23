#!/bin/bash
set -xe
exec > /var/log/atelsearch-setup.log 2>&1
BUCKET="__BUCKET__"
MODEL_TAR="__MODEL_TAR__"
APP=/opt/atelsearch

dd if=/dev/zero of=/swapfile bs=1M count=1024
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile

dnf -y install python3.11 python3.11-pip tar gzip
mkdir -p "$APP"
aws s3 cp "s3://${BUCKET}/code" "$APP" --recursive
mkdir -p "$APP/artifacts"
aws s3 cp "$MODEL_TAR" /tmp/model.tar.gz
tar -xzf /tmp/model.tar.gz -C "$APP/artifacts"
cd "$APP"
python3.11 -m pip install --upgrade pip
python3.11 -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python3.11 -m pip install --no-cache-dir numpy fastapi "uvicorn[standard]" pydantic
cat >/etc/systemd/system/atelsearch.service <<UNIT
[Unit]
Description=ATelSearch web app
After=network.target
[Service]
WorkingDirectory=${APP}
ExecStart=/usr/bin/python3.11 -m uvicorn app:app --host 0.0.0.0 --port 80
Restart=always
User=root
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable atelsearch
systemctl start atelsearch
