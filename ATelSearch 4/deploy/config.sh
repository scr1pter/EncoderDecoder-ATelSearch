#!/bin/bash
# config.sh - shared settings for every deploy script. EDIT the two ALL-CAPS
# values, then every other script "just works". The scripts do:  source config.sh
#
# Why a bucket suffix? S3 bucket names must be unique across ALL of AWS, so we
# tack your own unique string on the end.

# ---- EDIT THESE TWO ----
export AWS_REGION="us-east-1"
export BUCKET_SUFFIX="402705370547"     # e.g. your initials + numbers

# ---- derived names (you usually don't touch these) ----
export PROJECT="atelsearch"
export BUCKET="${PROJECT}-${BUCKET_SUFFIX}"
export S3_DATA="s3://${BUCKET}/data"
export S3_ARTIFACTS="s3://${BUCKET}/artifacts"
export S3_CODE="s3://${BUCKET}/code"

export SM_JOB_ROLE_NAME="${PROJECT}-sagemaker-role"
export EC2_ROLE_NAME="${PROJECT}-ec2-role"
export EC2_PROFILE_NAME="${PROJECT}-ec2-profile"
export LAMBDA_ROLE_NAME="${PROJECT}-lambda-role"
export SG_NAME="${PROJECT}-sg"
export KEY_NAME="${PROJECT}-key"
export INSTANCE_TAG="${PROJECT}-server"

# t3.micro = 2 vCPU / 4GB. 4GB gives headroom to load BOTH models + torch.
# (t3.small/2GB can work but risks running out of memory with the decoder.)
export EC2_INSTANCE_TYPE="t3.micro"
# SageMaker TRAINING instance (CPU). Bump to ml.m5.xlarge if training is slow.
export SM_INSTANCE_TYPE="ml.m5.large"

export AWS_PAGER=""   # stop the AWS CLI from opening a pager

echo "[config] region=${AWS_REGION}  bucket=${BUCKET}"
if [ "${BUCKET_SUFFIX}" = "402705370547" ]; then
  echo "[config] !! Edit BUCKET_SUFFIX in deploy/config.sh before continuing."
fi
