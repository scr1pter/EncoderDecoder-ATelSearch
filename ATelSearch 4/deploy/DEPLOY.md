# Deploy ATelSearch to AWS — one-day, beginner guide

Goal: a public link (like `http://12.34.56.78`) where anyone can use your search
+ chat UI. Architecture (the order we do it in):

```
  S3 (data) ──► SageMaker (train) ──► S3 (model.tar.gz) ──► EC2 (serves the web UI) ──► your link
                                                  ▲
                          Lambda (optional: auto-retrain when new data lands)
```

You run commands in **Terminal on your Mac**, inside the `deploy/` folder. I've
automated everything I can; you mostly paste one command per step and wait.

> 💸 **Money:** this costs a few dollars while it runs (SageMaker training a few
> $ for ~1 hr, EC2 ~$1/day for `t3.medium`). When you're done, run
> `99_teardown.sh` to stop all charges. Set a billing alert (Step 0).

---

## Step 0 — One-time setup (≈20 min)

1. **Make an AWS account:** <https://aws.amazon.com> → "Create an AWS Account".
2. **Billing alarm (do this!):** AWS console → *Billing and Cost Management* →
   *Budgets* → create a $10 monthly budget with an email alert. Safety net.
3. **Install the AWS CLI:**
   ```bash
   # Mac:
   curl "https://awscli.amazonaws.com/AWSCLIV2.pkg" -o "AWSCLIV2.pkg"
   sudo installer -pkg AWSCLIV2.pkg -target /
   aws --version
   ```
4. **Create an access key:** AWS console → click your name (top right) →
   *Security credentials* → *Access keys* → *Create access key* → "CLI" →
   copy the **Access key ID** and **Secret**.
5. **Log the CLI in:**
   ```bash
   aws configure
   # paste Access key ID, then Secret, region: us-east-1, output: json
   ```
   Test it: `aws sts get-caller-identity` should print your account number.
6. **Install the deploy tools** (boto3 + sagemaker), into your project's venv:
   ```bash
   cd /path/to/ATelSearch
   source .venv/bin/activate
   pip install -r deploy/deploy-requirements.txt
   ```

---

## Step 1 — Edit one file, then create S3 + permissions (≈3 min)

1. Open `deploy/config.sh` and change **`BUCKET_SUFFIX`** to something unique
   (e.g. your initials + numbers). Leave region as `us-east-1`.
2. Run:
   ```bash
   cd deploy
   source config.sh
   bash 01_s3_and_roles.sh
   ```
   This makes your S3 bucket, uploads the dataset + code, and creates the IAM
   roles for SageMaker, EC2, and Lambda. Wait ~10 seconds after it finishes
   (permissions need a moment to activate).

---

## Step 2 — Train on SageMaker (≈30–60 min, mostly waiting)

```bash
source config.sh          # if you opened a new terminal
python launch_sagemaker.py
```
This spins up a managed training machine, runs your `train.py`,
`classify.py`, and `train_decoder.py` on it, and writes the trained model to S3.
You'll see the training logs stream by. When it finishes it prints a line like:

```
Trained model is here:
  s3://atelsearch-XXX/artifacts/atelsearch-train-2026-.../output/model.tar.gz
```

**Copy that `s3://.../model.tar.gz` path** — you need it next.

> First time? Do a cheap test run to confirm the plumbing, then the full one:
> ```bash
> python launch_sagemaker.py --epochs 3 --decoder-epochs 4 --limit 400 --decoder-limit 400
> ```

---

## Step 3 — Launch EC2 and GET YOUR LINK (≈5 min)

```bash
source config.sh
bash 03_deploy_ec2.sh  s3://atelsearch-XXX/artifacts/atelsearch-train-.../output/model.tar.gz
```
(Or run `bash 03_deploy_ec2.sh` with no path and it auto-finds the newest model.)

It launches the server and prints:

```
When ready, open:   http://<your-public-ip>
```

The server needs **3–5 minutes** on first boot to install Python, download the
model, and start up. Then open that `http://<ip>` in your browser — **that's your
live link.** 🎉 Share it with anyone.

If the page doesn't load yet, wait a minute (it's still installing). To watch
progress: `ssh -i atelsearch-key.pem ec2-user@<ip>` then
`sudo tail -f /var/log/atelsearch-setup.log`.

---

## Step 4 — (Optional) Lambda auto-retrain

Make the system retrain itself whenever you add telegrams:

```bash
source config.sh
bash 04_deploy_lambda.sh
```
Now uploading a file to `s3://<bucket>/data/` automatically starts a new
SageMaker training job. Watch it in the AWS console → CloudWatch → Log groups →
`/aws/lambda/atelsearch-retrain`.

---

## Step 5 — Turn it off (stop paying)

```bash
source config.sh
bash 99_teardown.sh
```
Terminates the EC2 server, removes the Lambda, and optionally deletes the bucket.
Run this whenever you're not actively showing the demo. You can always redeploy
later with Steps 3 (or 1–3 if you deleted the bucket).

---

## If something breaks

- **`aws: command not found`** → redo Step 0.3.
- **`Unable to locate credentials`** → redo Step 0.5 (`aws configure`).
- **`BUCKET_SUFFIX … CHANGE-ME`** warning → edit `config.sh` (Step 1).
- **Bucket name already taken** → pick a different `BUCKET_SUFFIX`.
- **SageMaker `ResourceLimitExceeded`** → new accounts sometimes can't use
  `ml.m5.large` until AWS raises your quota; request an increase in
  *Service Quotas* → SageMaker, or try `ml.m5.xlarge`/`ml.c5.large`.
- **Web page won't load after 5 min** → SSH in (command printed in Step 3) and
  read `/var/log/atelsearch-setup.log` for the error.
- **Forgot the link/IP** →
  `aws ec2 describe-instances --filters Name=tag:Name,Values=atelsearch-server --query 'Reservations[].Instances[].PublicIpAddress' --output text`

---

## Want a real domain name instead of an IP?

The link is an IP (`http://12.34.56.78`). To get something like
`atelsearch.yourname.com` with HTTPS, that's a follow-on: register a domain in
**Route 53**, put an **Application Load Balancer** + **ACM certificate** in front
of the EC2 instance. Ask me and I'll walk you through it — but the IP link works
for demos today.
