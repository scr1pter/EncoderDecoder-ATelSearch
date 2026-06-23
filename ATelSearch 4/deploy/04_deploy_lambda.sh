#!/bin/bash
# 04_deploy_lambda.sh  (OPTIONAL, advanced)
# Deploys the serverless auto-retrain function and wires it to S3:
# uploading new telegrams to s3://bucket/data/ will kick off SageMaker training.
#
#   source config.sh && bash 04_deploy_lambda.sh
set -e
cd "$(dirname "$0")"
source ./config.sh
REPO="$(cd .. && pwd)"

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
ROLE_ARN="arn:aws:iam::${ACCOUNT}:role/${LAMBDA_ROLE_NAME}"
FUNC="${PROJECT}-retrain"

# AWS Deep Learning Container for PyTorch 2.2 CPU training (us-east-1).
# If you changed region, update the account prefix per AWS DLC docs.
TRAINING_IMAGE="763104351884.dkr.ecr.${AWS_REGION}.amazonaws.com/pytorch-training:2.2.0-cpu-py310-ubuntu20.04-sagemaker"

echo "=== 1) package code as sourcedir.tar.gz for SageMaker ==="
TAR=$(mktemp -d)/sourcedir.tar.gz
( cd "$REPO" && tar --exclude=".venv" --exclude="__pycache__" --exclude="artifacts" \
    -czf "$TAR" . )
aws s3 cp "$TAR" "s3://${BUCKET}/code/sourcedir.tar.gz"
SOURCEDIR="s3://${BUCKET}/code/sourcedir.tar.gz"

echo "=== 2) zip + create the Lambda function ==="
ZIP=$(mktemp -d)/fn.zip
( cd "$(mktemp -d)" && cp "${REPO}/deploy/lambda_retrain.py" . && zip -q "$ZIP" lambda_retrain.py )

ENVVARS="Variables={REGION=${AWS_REGION},ROLE_ARN=${ROLE_ARN},BUCKET=${BUCKET},TRAINING_IMAGE=${TRAINING_IMAGE},SOURCEDIR=${SOURCEDIR}}"

if aws lambda get-function --function-name "${FUNC}" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "${FUNC}" --zip-file "fileb://${ZIP}"
  aws lambda update-function-configuration --function-name "${FUNC}" --environment "${ENVVARS}"
else
  aws lambda create-function --function-name "${FUNC}" \
    --runtime python3.12 --role "${ROLE_ARN}" \
    --handler lambda_retrain.handler --timeout 60 --memory-size 256 \
    --zip-file "fileb://${ZIP}" --environment "${ENVVARS}"
fi

echo "=== 3) allow S3 to invoke the Lambda + add the bucket trigger ==="
aws lambda add-permission --function-name "${FUNC}" \
  --statement-id s3invoke --action lambda:InvokeFunction \
  --principal s3.amazonaws.com --source-arn "arn:aws:s3:::${BUCKET}" 2>/dev/null || true

LAMBDA_ARN=$(aws lambda get-function --function-name "${FUNC}" \
  --query 'Configuration.FunctionArn' --output text)
aws s3api put-bucket-notification-configuration --bucket "${BUCKET}" \
  --notification-configuration "{
    \"LambdaFunctionConfigurations\":[{
      \"LambdaFunctionArn\":\"${LAMBDA_ARN}\",
      \"Events\":[\"s3:ObjectCreated:*\"],
      \"Filter\":{\"Key\":{\"FilterRules\":[{\"Name\":\"prefix\",\"Value\":\"data/\"}]}}
    }]}"

echo ""
echo "Done. Now uploading anything to s3://${BUCKET}/data/ auto-starts retraining."
echo "Watch it in CloudWatch Logs -> /aws/lambda/${FUNC}"
