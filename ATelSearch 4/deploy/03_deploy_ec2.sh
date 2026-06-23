#!/bin/bash
# 03_deploy_ec2.sh
# Launches an EC2 instance that downloads your trained model from S3 and serves
# the web app on port 80. Pass the model.tar.gz S3 path printed by SageMaker:
#
#   source config.sh
#   bash 03_deploy_ec2.sh s3://atelsearch-XXX/artifacts/atelsearch-train-YYYY/output/model.tar.gz
#
# If you omit it, the script tries to auto-find the newest model.tar.gz.
set -e
cd "$(dirname "$0")"
source ./config.sh

MODEL_TAR="$1"
if [ -z "$MODEL_TAR" ]; then
  echo "[ec2] no model path given; auto-finding newest model.tar.gz ..."
  MODEL_TAR=$(aws s3 ls "s3://${BUCKET}/artifacts/" --recursive \
    | grep 'model.tar.gz' | sort | tail -1 | awk '{print $4}')
  [ -n "$MODEL_TAR" ] && MODEL_TAR="s3://${BUCKET}/${MODEL_TAR}"
fi
[ -z "$MODEL_TAR" ] && { echo "Could not find a model.tar.gz. Run SageMaker first."; exit 1; }
echo "[ec2] using model: ${MODEL_TAR}"

# --- security group: allow HTTP(80) + SSH(22) ---
if ! aws ec2 describe-security-groups --group-names "${SG_NAME}" >/dev/null 2>&1; then
  VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true \
        --query 'Vpcs[0].VpcId' --output text)
  SG_ID=$(aws ec2 create-security-group --group-name "${SG_NAME}" \
        --description "ATelSearch web" --vpc-id "$VPC" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
        --protocol tcp --port 80 --cidr 0.0.0.0/0
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
        --protocol tcp --port 22 --cidr 0.0.0.0/0
  echo "[ec2] created security group ${SG_ID}"
else
  SG_ID=$(aws ec2 describe-security-groups --group-names "${SG_NAME}" \
        --query 'SecurityGroups[0].GroupId' --output text)
fi

# --- key pair (so you can SSH in if needed) ---
if [ ! -f "${KEY_NAME}.pem" ] && ! aws ec2 describe-key-pairs --key-names "${KEY_NAME}" >/dev/null 2>&1; then
  aws ec2 create-key-pair --key-name "${KEY_NAME}" \
        --query KeyMaterial --output text > "${KEY_NAME}.pem"
  chmod 400 "${KEY_NAME}.pem"
  echo "[ec2] saved SSH key to deploy/${KEY_NAME}.pem"
fi

# --- newest Amazon Linux 2023 AMI ---
AMI=$(aws ssm get-parameters \
  --names /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --query 'Parameters[0].Value' --output text)
echo "[ec2] AMI: ${AMI}"

# --- fill placeholders in the user-data ---
USERDATA=$(mktemp)
sed -e "s|__BUCKET__|${BUCKET}|g" -e "s|__MODEL_TAR__|${MODEL_TAR}|g" \
    ec2_userdata.sh > "$USERDATA"

# --- launch ---
IID=$(aws ec2 run-instances \
  --image-id "$AMI" \
  --instance-type "${EC2_INSTANCE_TYPE}" \
  --iam-instance-profile Name="${EC2_PROFILE_NAME}" \
  --security-group-ids "$SG_ID" \
  --key-name "${KEY_NAME}" \
  --user-data "file://${USERDATA}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${INSTANCE_TAG}}]" \
  --query 'Instances[0].InstanceId' --output text)
echo "[ec2] launched instance ${IID}"

aws ec2 wait instance-running --instance-ids "$IID"
IP=$(aws ec2 describe-instances --instance-ids "$IID" \
     --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

echo ""
echo "==================================================================="
echo "  EC2 is booting and installing the app (takes ~3-5 minutes)."
echo "  When ready, open:   http://${IP}"
echo ""
echo "  Instance: ${IID}"
echo "  SSH:      ssh -i ${KEY_NAME}.pem ec2-user@${IP}"
echo "  Logs:     sudo tail -f /var/log/atelsearch-setup.log"
echo "==================================================================="
echo "${IID}" > .last_instance_id
