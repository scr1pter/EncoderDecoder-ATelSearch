"""
lambda_retrain.py - An AWS Lambda function (serverless).

Trigger: a new/updated file under s3://<bucket>/data/ .
Action : start a SageMaker training job that retrains the models on the new data
         and writes fresh artifacts back to S3.

This ties the whole pipeline together with zero servers running: drop new
telegrams into S3, and the model retrains itself. The base Lambda runtime
already includes boto3, so this needs no extra packages.

Environment variables (set by 04_deploy_lambda.sh):
    REGION, ROLE_ARN, BUCKET, TRAINING_IMAGE, SOURCEDIR
"""

import os
import time
import boto3


def handler(event, context):
    region = os.environ["REGION"]
    role = os.environ["ROLE_ARN"]
    bucket = os.environ["BUCKET"]
    image = os.environ["TRAINING_IMAGE"]
    sourcedir = os.environ["SOURCEDIR"]          # s3://.../sourcedir.tar.gz

    # what triggered us (for the logs)
    try:
        rec = event["Records"][0]["s3"]
        key = rec["object"]["key"]
        print(f"[lambda] change detected: s3://{bucket}/{key}")
    except Exception:
        print("[lambda] invoked without an S3 record; continuing")

    sm = boto3.client("sagemaker", region_name=region)
    job = f"atelsearch-auto-{int(time.time())}"

    sm.create_training_job(
        TrainingJobName=job,
        RoleArn=role,
        AlgorithmSpecification={
            "TrainingImage": image,
            "TrainingInputMode": "File",
        },
        HyperParameters={
            # SageMaker convention: run our script from the uploaded sourcedir
            "sagemaker_program": "deploy/sagemaker_train.py",
            "sagemaker_submit_directory": sourcedir,
            "epochs": "8",
            "decoder-epochs": "12",
        },
        InputDataConfig=[{
            "ChannelName": "training",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"s3://{bucket}/data",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/artifacts"},
        ResourceConfig={
            "InstanceType": "ml.m5.large",
            "InstanceCount": 1,
            "VolumeSizeInGB": 20,
        },
        StoppingCondition={"MaxRuntimeInSeconds": 6 * 60 * 60},
    )
    print(f"[lambda] started SageMaker training job: {job}")
    return {"started": job}
