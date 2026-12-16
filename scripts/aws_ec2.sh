#!/usr/bin/env bash
# Manage the free-tier EC2 deployment of TXT RAG with the AWS CLI.
#
#   scripts/aws_ec2.sh up        create secret, IAM role, security group, instance; print URL
#   scripts/aws_ec2.sh status    show state and URL
#   scripts/aws_ec2.sh deploy    redeploy latest main on the running instance (via SSM)
#   scripts/aws_ec2.sh stop      stop the instance (no compute charges while stopped)
#   scripts/aws_ec2.sh start     start it again (new public IP -> new URL, printed)
#   scripts/aws_ec2.sh ci-setup  GitHub OIDC role so Actions can redeploy (no AWS keys in GitHub)
#   scripts/aws_ec2.sh destroy   terminate instance and delete everything this script created
#
# Env: AWS_REGION (default: CLI default or ap-south-1), KEYS_FILE (dotenv with GROQ_API_KEY;
# default: $SECRET_PATH_API_KEYS_AGENT), REPO (default abhishekji1/txt-rag).
set -euo pipefail
export MSYS_NO_PATHCONV=1 AWS_PAGER=""   # Git Bash: don't rewrite "/txt-rag/..." into Windows paths

NAME=txt-rag
REPO="${REPO:-abhishekji1/txt-rag}"
PARAM="/$NAME/GROQ_API_KEY"
ROLE="$NAME-ec2-role"
PROFILE="$NAME-ec2-profile"
SG_NAME="$NAME-web"
GHA_ROLE="$NAME-github-deploy"
REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null || true)}"
REGION="${REGION:-ap-south-1}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
aws() { command aws --region "$REGION" "$@"; }
# aws.exe on Windows can't open Git Bash paths like /tmp/...; convert for file:// arguments.
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
TMPFILES=()
cleanup() { [ ${#TMPFILES[@]} -eq 0 ] || rm -f "${TMPFILES[@]}"; }
trap cleanup EXIT   # always remove temp files (one of them holds the secret), even on errors

instance_id() {
  aws ec2 describe-instances \
    --filters "Name=tag:App,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].InstanceId' --output text
}

print_url() {
  local id ip
  id=$(instance_id)
  [ -n "$id" ] || { echo "No $NAME instance."; return; }
  ip=$(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  echo "Instance $id  state=$(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].State.Name' --output text)"
  [ "$ip" != "None" ] && echo "URL: https://${ip//./-}.sslip.io   (fallback: http://$ip)"
}

wait_healthy() {
  local ip url
  ip=$(aws ec2 describe-instances --instance-ids "$(instance_id)" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  url="http://$ip/api/health"
  echo "Waiting for the app to come up at $url (first boot builds the image: ~3-6 min)..."
  for _ in $(seq 1 60); do
    if curl -sf --max-time 5 "$url" >/dev/null; then echo "Healthy."; print_url; return 0; fi
    sleep 10
  done
  echo "Not healthy after 10 min. Check: aws ssm start-session --target $(instance_id)  then  journalctl -u txt-rag"
  return 1
}

put_secret() {
  local file="${KEYS_FILE:-${SECRET_PATH_API_KEYS_AGENT:-}}"
  file="${file%\"}"; file="${file#\"}"
  [ -f "$file" ] || { echo "Set KEYS_FILE to a dotenv file containing GROQ_API_KEY"; exit 1; }
  local tmp; tmp="$(mktemp)"; TMPFILES+=("$tmp"); chmod 600 "$tmp"
  # Build the request JSON from the key without echoing it or putting it on a command line.
  grep -E '^\s*GROQ_API_KEY\s*=' "$file" | head -1 | sed -E 's/^[^=]*=\s*//; s/^["'\'']//; s/["'\'']\s*$//' \
    | python -c 'import json,sys; print(json.dumps({"Name": sys.argv[1], "Type": "SecureString", "Overwrite": True, "Value": sys.stdin.read().strip()}))' "$PARAM" > "$tmp"
  aws ssm put-parameter --cli-input-json "file://$(native "$tmp")" >/dev/null
  rm -f "$tmp"
  echo "Secret stored in SSM Parameter Store: $PARAM (SecureString)"
}

ensure_role() {
  local acct; acct=$(aws sts get-caller-identity --query Account --output text)
  if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
    aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
      '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
    aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  fi
  aws iam put-role-policy --role-name "$ROLE" --policy-name read-groq-key --policy-document \
    "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"ssm:GetParameter\",\"Resource\":\"arn:aws:ssm:$REGION:$acct:parameter$PARAM\"}]}"
  if ! aws iam get-instance-profile --instance-profile-name "$PROFILE" >/dev/null 2>&1; then
    aws iam create-instance-profile --instance-profile-name "$PROFILE" >/dev/null
    aws iam add-role-to-instance-profile --instance-profile-name "$PROFILE" --role-name "$ROLE"
    echo "IAM role created; waiting for it to propagate..."; sleep 15
  fi
}

ensure_sg() {
  local vpc sg
  vpc=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
  sg=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$vpc" \
       --query 'SecurityGroups[0].GroupId' --output text)
  if [ "$sg" = "None" ]; then
    sg=$(aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$vpc" \
         --description "TXT RAG: HTTP/HTTPS only, no SSH (use SSM)" --query GroupId --output text)
    for port in 80 443; do
      aws ec2 authorize-security-group-ingress --group-id "$sg" --ip-permissions \
        "IpProtocol=tcp,FromPort=$port,ToPort=$port,IpRanges=[{CidrIp=0.0.0.0/0}],Ipv6Ranges=[{CidrIpv6=::/0}]" >/dev/null
    done
  fi
  echo "$sg"
}

pick_type() {
  local free
  free=$(aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true \
         --query 'InstanceTypes[].InstanceType' --output text | tr '\t' '\n')
  for t in t3.micro t2.micro t3.small; do
    grep -qx "$t" <<<"$free" && { echo "$t"; return; }
  done
  echo "No t2/t3 free-tier type found; eligible: $free" >&2; exit 1
}

cmd_up() {
  if [ -n "$(instance_id)" ]; then echo "Instance already exists."; print_url; exit 0; fi
  put_secret
  ensure_role
  local sg type ami ud
  sg=$(ensure_sg)
  type=$(pick_type)
  ami=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
        --query Parameter.Value --output text)
  ud="$(mktemp)"; TMPFILES+=("$ud"); sed "s#__REPO_URL__#https://github.com/$REPO.git#" "$HERE/deploy/ec2/user-data.sh" > "$ud"
  echo "Launching $type ($ami) in $REGION..."
  aws ec2 run-instances --image-id "$ami" --instance-type "$type" \
    --iam-instance-profile "Name=$PROFILE" --security-group-ids "$sg" \
    --user-data "file://$(native "$ud")" \
    --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
    --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":8,"VolumeType":"gp3","Encrypted":true,"DeleteOnTermination":true}}]' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=App,Value=$NAME}]" \
    --query 'Instances[0].InstanceId' --output text
  rm -f "$ud"
  aws ec2 wait instance-running --instance-ids "$(instance_id)"
  wait_healthy
}

cmd_deploy() {
  local id cmd status
  id=$(aws ec2 describe-instances --filters "Name=tag:App,Values=$NAME" Name=instance-state-name,Values=running \
       --query 'Reservations[].Instances[].InstanceId' --output text)
  [ -n "$id" ] || { echo "No running instance."; exit 1; }
  cmd=$(aws ssm send-command --instance-ids "$id" --document-name AWS-RunShellScript \
        --parameters 'commands=["bash /opt/txt-rag/deploy/ec2/deploy.sh"]' --query Command.CommandId --output text)
  for _ in $(seq 1 60); do
    status=$(aws ssm get-command-invocation --command-id "$cmd" --instance-id "$id" --query Status --output text 2>/dev/null || echo Pending)
    case "$status" in Success|Failed|Cancelled|TimedOut) break;; esac; sleep 10
  done
  aws ssm get-command-invocation --command-id "$cmd" --instance-id "$id" --query StandardOutputContent --output text
  [ "$status" = Success ] || { echo "Deploy $status"; exit 1; }
}

cmd_ci_setup() {
  local acct provider
  acct=$(aws sts get-caller-identity --query Account --output text)
  provider="arn:aws:iam::$acct:oidc-provider/token.actions.githubusercontent.com"
  aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$provider" >/dev/null 2>&1 || \
    aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
      --client-id-list sts.amazonaws.com >/dev/null
  local gh; gh=$(command -v gh || echo "/c/Program Files/GitHub CLI/gh.exe")
  # Ask GitHub for the exact OIDC subject prefix: newer repos use the immutable form
  # "repo:owner@<id>/name@<id>" instead of "repo:owner/name".
  local prefix
  prefix=$("$gh" api "repos/$REPO/actions/oidc/customization/sub" -q '.sub_claim_prefix // empty' 2>/dev/null || true)
  prefix="${prefix:-repo:$REPO}"
  echo "OIDC subject: $prefix:ref:refs/heads/main"
  local trust
  trust="{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Principal\":{\"Federated\":\"$provider\"},\"Action\":\"sts:AssumeRoleWithWebIdentity\",\"Condition\":{\"StringEquals\":{\"token.actions.githubusercontent.com:aud\":\"sts.amazonaws.com\",\"token.actions.githubusercontent.com:sub\":\"$prefix:ref:refs/heads/main\"}}}]}"
  if aws iam get-role --role-name "$GHA_ROLE" >/dev/null 2>&1; then
    aws iam update-assume-role-policy --role-name "$GHA_ROLE" --policy-document "$trust"
  else
    aws iam create-role --role-name "$GHA_ROLE" --assume-role-policy-document "$trust" >/dev/null
  fi
  # Least privilege: run shell commands only on instances tagged App=txt-rag, and read results.
  aws iam put-role-policy --role-name "$GHA_ROLE" --policy-name ssm-redeploy --policy-document "{
    \"Version\":\"2012-10-17\",\"Statement\":[
      {\"Effect\":\"Allow\",\"Action\":\"ssm:SendCommand\",\"Resource\":\"arn:aws:ec2:$REGION:$acct:instance/*\",
       \"Condition\":{\"StringEquals\":{\"ssm:resourceTag/App\":\"$NAME\"}}},
      {\"Effect\":\"Allow\",\"Action\":\"ssm:SendCommand\",\"Resource\":\"arn:aws:ssm:$REGION::document/AWS-RunShellScript\"},
      {\"Effect\":\"Allow\",\"Action\":[\"ssm:GetCommandInvocation\",\"ec2:DescribeInstances\"],\"Resource\":\"*\"}]}"
  local arn; arn=$(aws iam get-role --role-name "$GHA_ROLE" --query Role.Arn --output text)
  "$gh" variable set AWS_ROLE_ARN --repo "$REPO" --body "$arn"
  "$gh" variable set AWS_REGION --repo "$REPO" --body "$REGION"
  echo "GitHub Actions can now redeploy EC2 via role $GHA_ROLE (OIDC, main branch only)."
}

cmd_destroy() {
  local id; id=$(instance_id)
  if [ -n "$id" ]; then aws ec2 terminate-instances --instance-ids $id >/dev/null; aws ec2 wait instance-terminated --instance-ids $id; fi
  local sg; sg=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" --query 'SecurityGroups[0].GroupId' --output text)
  [ "$sg" != "None" ] && aws ec2 delete-security-group --group-id "$sg" || true
  aws iam remove-role-from-instance-profile --instance-profile-name "$PROFILE" --role-name "$ROLE" 2>/dev/null || true
  aws iam delete-instance-profile --instance-profile-name "$PROFILE" 2>/dev/null || true
  aws iam delete-role-policy --role-name "$ROLE" --policy-name read-groq-key 2>/dev/null || true
  aws iam detach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore 2>/dev/null || true
  aws iam delete-role --role-name "$ROLE" 2>/dev/null || true
  aws iam delete-role-policy --role-name "$GHA_ROLE" --policy-name ssm-redeploy 2>/dev/null || true
  aws iam delete-role --role-name "$GHA_ROLE" 2>/dev/null || true
  aws ssm delete-parameter --name "$PARAM" 2>/dev/null || true
  echo "Destroyed. (The account-wide GitHub OIDC provider is left in place; it costs nothing.)"
}

case "${1:-}" in
  up) cmd_up ;;
  status) print_url ;;
  deploy) cmd_deploy ;;
  stop) aws ec2 stop-instances --instance-ids $(instance_id) >/dev/null && echo "Stopping. EBS storage (8 GB) remains." ;;
  start) aws ec2 start-instances --instance-ids $(instance_id) >/dev/null && aws ec2 wait instance-running --instance-ids $(instance_id) && wait_healthy ;;
  ci-setup) cmd_ci_setup ;;
  destroy) cmd_destroy ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
