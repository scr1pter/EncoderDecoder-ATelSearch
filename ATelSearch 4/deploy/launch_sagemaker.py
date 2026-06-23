import os, sys, time, json, tarfile, argparse
import boto3

def env(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"Missing env var {name}. Did you run: source config.sh ?")
    return v

def make_tarball(repo, out):
    skip = {".venv", "__pycache__", "artifacts", ".git", ".DS_Store"}
    with tarfile.open(out, "w:gz") as t:
        for name in os.listdir(repo):
            if name in skip:
                continue
            t.add(os.path.join(repo, name), arcname=name)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--decoder-epochs", type=int, default=12)
    ap.add_argument("--decoder-limit", type=int, default=0)
    ap.add_argument("--no-decoder", action="store_true")
    args = ap.parse_args()

    region = env("AWS_REGION", "us-east-1")
    bucket = env("BUCKET")
    role_name = env("SM_JOB_ROLE_NAME")
    instance = env("SM_INSTANCE_TYPE", "ml.m5.large")

    sess = boto3.Session(region_name=region)
    account = sess.client("sts").get_caller_identity()["Account"]
    role_arn = f"arn:aws:iam::{account}:role/{role_name}"
    sm = sess.client("sagemaker")
    s3 = sess.client("s3")

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("[launch] packaging code -> sourcedir.tar.gz ...")
    tar = "/tmp/atelsearch_sourcedir.tar.gz"
    make_tarball(repo, tar)
    s3.upload_file(tar, bucket, "code/sourcedir.tar.gz")
    sourcedir = f"s3://{bucket}/code/sourcedir.tar.gz"

    image = (f"763104351884.dkr.ecr.{region}.amazonaws.com/"
             f"pytorch-training:2.2.0-cpu-py310-ubuntu20.04-sagemaker")
    job = f"atelsearch-train-{int(time.time())}"

    hp = {
        "sagemaker_program": "deploy/sagemaker_train.py",
        "sagemaker_submit_directory": sourcedir,
        "epochs": args.epochs,
        "limit": args.limit,
        "train-classifier": 1,
        "train-decoder": 0 if args.no_decoder else 1,
        "decoder-epochs": args.decoder_epochs,
        "decoder-limit": args.decoder_limit,
    }
    hp = {k: json.dumps(v) for k, v in hp.items()}

    print(f"[launch] region={region}  instance={instance}")
    print(f"[launch] starting training job: {job}")
    sm.create_training_job(
        TrainingJobName=job,
        RoleArn=role_arn,
        AlgorithmSpecification={"TrainingImage": image, "TrainingInputMode": "File"},
        HyperParameters=hp,
        InputDataConfig=[{
            "ChannelName": "training",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"s3://{bucket}/data",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/artifacts"},
        ResourceConfig={"InstanceType": instance, "InstanceCount": 1,
                        "VolumeSizeInGB": 20},
        StoppingCondition={"MaxRuntimeInSeconds": 6 * 60 * 60},
    )

    print("[launch] submitted. Watching status (Ctrl-C just stops watching) ...")
    last = None
    while True:
        d = sm.describe_training_job(TrainingJobName=job)
        st = d["TrainingJobStatus"]; sec = d.get("SecondaryStatus", "")
        if (st, sec) != last:
            print(f"   {st} / {sec}   [{time.strftime('%H:%M:%S')}]", flush=True)
            last = (st, sec)
        if st in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(20)

    if d["TrainingJobStatus"] == "Completed":
        print("\n[launch] DONE. Trained model is here:")
        print("   " + d["ModelArtifacts"]["S3ModelArtifacts"])
        print("Next:  bash 03_deploy_ec2.sh")
    else:
        print("\n[launch] job did NOT complete:", d.get("FailureReason", "(no reason)"))
        print("Logs: CloudWatch -> /aws/sagemaker/TrainingJobs -> " + job)
        sys.exit(1)

if __name__ == "__main__":
    main()
