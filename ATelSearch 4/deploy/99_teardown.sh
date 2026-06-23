#!/bin/bash
# 99_teardown.sh - delete everything so AWS stops charging you.
# Run this when you're done demoing. It is safe to run more than once.
#
#   source config.sh && bash 99_teardown.sh
cd "$(dirname "$0")"
source ./config.sh
echo "This will terminate the EC2 server, delete the Lambda, and (optionally) the bucket."
read -r -p "Continue? type yes: " ok
[ "$ok" = "yes" ] || exit 0

# EC2 instance(s) tagged for this project
IIDS=$(aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=${INSTANCE_TAG}" "Name=instance-state-name,Values=running,pending,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [ -n "$IIDS" ]; then
  echo "[teardown] terminating EC2: $IIDS"
  aws ec2 terminate-instances --instance-ids $IIDS >/dev/null
  aws ec2 wait instance-terminated --instance-ids $IIDS || true
fi

# Lambda + its S3 trigger
aws s3api put-bucket-notification-configuration --bucket "${BUCKET}" \
  --notification-configuration '{}' 2>/dev/null || true
aws lambda delete-function --function-name "${PROJECT}-retrain" 2>/dev/null || true

# security group + key pair
aws ec2 delete-security-group --group-name "${SG_NAME}" 2>/dev/null || true
aws ec2 delete-key-pair --key-name "${KEY_NAME}" 2>/dev/null || true
rm -f "${KEY_NAME}.pem" .last_instance_id

read -r -p "Also DELETE the S3 bucket ${BUCKET} and all its data? type delete: " db
if [ "$db" = "delete" ]; then
  aws s3 rb "s3://${BUCKET}" --force || true
  echo "[teardown] bucket deleted."
fi

echo "[teardown] done. (IAM roles left in place; they cost nothing. Delete them"
echo "           in the IAM console if you want a totally clean slate.)"
