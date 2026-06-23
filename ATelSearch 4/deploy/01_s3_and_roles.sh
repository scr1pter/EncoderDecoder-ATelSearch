#!/bin/bash
# 01_s3_and_roles.sh
# Creates the S3 bucket, uploads the dataset + code, and creates the three IAM
# roles we need (SageMaker, EC2, Lambda). Safe to re-run -- it skips things that
# already exist.
#
#   cd deploy && source config.sh && bash 01_s3_and_roles.sh
set -e
cd "$(dirname "$0")"
source ./config.sh
REPO="$(cd .. && pwd)"   # the ATelSearch project root

echo "=== 1) S3 bucket: ${BUCKET} ==="
if aws s3api head-bucket --bucket "${BUCKET}" 2>/dev/null; then
  echo "    bucket already exists."
else
  if [ "${AWS_REGION}" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "${BUCKET}" --region "${AWS_REGION}"
  else
    aws s3api create-bucket --bucket "${BUCKET}" --region "${AWS_REGION}" \
      --create-bucket-configuration LocationConstraint="${AWS_REGION}"
  fi
  echo "    created."
fi

echo "=== 2) upload dataset + code ==="
aws s3 cp "${REPO}/data" "${S3_DATA}" --recursive --exclude "*" \
  --include "Atels_text.txt" --include "Processed_Atels.csv"
# upload the source (python + web UI + requirements) so SageMaker and EC2 can use it.
# Filters apply IN ORDER: include what we want, then exclude venv/cache last.
aws s3 cp "${REPO}" "${S3_CODE}" --recursive \
  --exclude "*" --include "*.py" --include "static/*" --include "requirements.txt" \
  --exclude ".venv/*" --exclude "*/__pycache__/*"
echo "    data -> ${S3_DATA}"
echo "    code -> ${S3_CODE}"

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"

make_role () {  # $1 role name, $2 service principal
  local name="$1" svc="$2"
  if aws iam get-role --role-name "${name}" >/dev/null 2>&1; then
    echo "    role ${name} exists."
  else
    aws iam create-role --role-name "${name}" \
      --assume-role-policy-document "{
        \"Version\":\"2012-10-17\",
        \"Statement\":[{\"Effect\":\"Allow\",
          \"Principal\":{\"Service\":\"${svc}\"},
          \"Action\":\"sts:AssumeRole\"}]}" >/dev/null
    echo "    created role ${name}."
  fi
}

echo "=== 3) IAM roles ==="
make_role "${SM_JOB_ROLE_NAME}" "sagemaker.amazonaws.com"
aws iam attach-role-policy --role-name "${SM_JOB_ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess || true
aws iam attach-role-policy --role-name "${SM_JOB_ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess || true

make_role "${EC2_ROLE_NAME}" "ec2.amazonaws.com"
aws iam attach-role-policy --role-name "${EC2_ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess || true
if ! aws iam get-instance-profile --instance-profile-name "${EC2_PROFILE_NAME}" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "${EC2_PROFILE_NAME}" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "${EC2_PROFILE_NAME}" \
    --role-name "${EC2_ROLE_NAME}"
  echo "    created instance profile ${EC2_PROFILE_NAME}."
fi

make_role "${LAMBDA_ROLE_NAME}" "lambda.amazonaws.com"
aws iam attach-role-policy --role-name "${LAMBDA_ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole || true
aws iam attach-role-policy --role-name "${LAMBDA_ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess || true
aws iam attach-role-policy --role-name "${LAMBDA_ROLE_NAME}" \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess || true

echo ""
echo "Account: ${ACCOUNT}"
echo "Done. IAM permissions take ~10s to propagate -- wait a moment before step 2."
echo "Next:  python launch_sagemaker.py"
