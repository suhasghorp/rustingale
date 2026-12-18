#!/usr/bin/env bash
# Deploys the rustingale MCP server to Azure Container Apps (Consumption plan). See README.md.
#
#   az login                                      # once
#   gh auth refresh -h github.com -s write:packages  # once, to push to ghcr.io
#   tools/rustingale-mcp/deploy/azure.sh          # create or update
#
# The image is public on ghcr.io. The server requires the X-Internal-Gateway-Secret header, whose
# value is kept in ~/.config/rustingale-mcp/gateway-secret and in a Container Apps secret.
#
# Remove everything with: az group delete --name rustingale-mcp
set -euo pipefail

RESOURCE_GROUP=${RESOURCE_GROUP:-rustingale-mcp}
LOCATION=${LOCATION:-eastus}
ENV_NAME=${ENV_NAME:-rustingale-mcp-env}
APP_NAME=${APP_NAME:-rustingale-mcp}
IMAGE_REPO=${IMAGE_REPO:-ghcr.io/suhasghorp/rustingale-mcp}
SECRET_FILE=${SECRET_FILE:-$HOME/.config/rustingale-mcp/gateway-secret}

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo_root"

die() { echo "error: $*" >&2; exit 1; }

# The tag names a commit, so the files that go into the image must match that commit.
[[ -z $(git status --porcelain -- crates Cargo.toml tools/rustingale-mcp/{src,data,Cargo.toml,Cargo.lock,Dockerfile}) ]] \
    || die "commit your changes to the server or crates first"
image="$IMAGE_REPO:$(git rev-parse --short=12 HEAD)"

subscription=$(az account show --query name -o tsv) || die "run 'az login' first"
echo "Subscription: $subscription"
echo "Image:        $image"

if [[ ! -s $SECRET_FILE ]]; then
    mkdir -p "$(dirname "$SECRET_FILE")"
    (umask 077; openssl rand -hex 32 > "$SECRET_FILE")
fi
secret=$(<"$SECRET_FILE")

echo "==> Building and pushing the image"
# The Docker context is part of the config replaced below, so keep its address.
docker_host=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
docker build --platform linux/amd64 -f tools/rustingale-mcp/Dockerfile \
    --label org.opencontainers.image.source=https://github.com/suhasghorp/rustingale \
    -t "$image" .
# A throwaway Docker config: the usual credential store may need a passphrase prompt.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -m 700 "$work/push" "$work/anonymous"
auth=$(printf '%s:%s' "$(gh api user --jq .login)" "$(gh auth token)" | base64 -w0)
(umask 077; printf '{"auths":{"ghcr.io":{"auth":"%s"}}}' "$auth" > "$work/push/config.json")
DOCKER_CONFIG=$work/push DOCKER_HOST=$docker_host docker push "$image"

# Azure pulls anonymously, and new ghcr.io packages start private.
DOCKER_CONFIG=$work/anonymous DOCKER_HOST=$docker_host docker manifest inspect "$image" >/dev/null 2>&1 \
    || die "the image is private. Make it public under Package settings > Change visibility at
  https://github.com/users/suhasghorp/packages/container/rustingale-mcp/settings
then run this script again"

echo "==> Preparing Azure"
for provider in Microsoft.App Microsoft.OperationalInsights; do
    az provider register --namespace "$provider" --wait
done
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" -o none
if ! az containerapp env show -g "$RESOURCE_GROUP" -n "$ENV_NAME" -o none 2>/dev/null; then
    # No Log Analytics workspace: 'az containerapp logs show' still streams live logs.
    az containerapp env create -g "$RESOURCE_GROUP" -n "$ENV_NAME" -l "$LOCATION" \
        --logs-destination none -o none
fi
domain=$(az containerapp env show -g "$RESOURCE_GROUP" -n "$ENV_NAME" \
    --query properties.defaultDomain -o tsv)
host="$APP_NAME.$domain"

# One replica at most: curve IDs are cached in memory, so a second replica would not know them.
# It also caps what the app can cost.
settings=(
    --image "$image" --cpu 0.5 --memory 1Gi --min-replicas 0 --max-replicas 1
)
env_vars=(
    RUST_LOG=info
    MCP_MAX_CONCURRENT_JOBS=2
    MCP_RATE_LIMIT_RPM=120
    "MCP_ALLOWED_HOSTS=$host"
    "MCP_PUBLIC_BASE_URL=https://$host"
    MCP_GATEWAY_SECRET=secretref:gateway-secret
)

echo "==> Deploying"
if az containerapp show -g "$RESOURCE_GROUP" -n "$APP_NAME" -o none 2>/dev/null; then
    az containerapp secret set -g "$RESOURCE_GROUP" -n "$APP_NAME" \
        --secrets "gateway-secret=$secret" -o none
    # The suffix forces a new revision, so a changed secret takes effect too.
    az containerapp update -g "$RESOURCE_GROUP" -n "$APP_NAME" "${settings[@]}" \
        --set-env-vars "${env_vars[@]}" --revision-suffix "r$(date +%s)" -o none
else
    az containerapp create -g "$RESOURCE_GROUP" -n "$APP_NAME" --environment "$ENV_NAME" \
        "${settings[@]}" --ingress external --target-port 8080 \
        --secrets "gateway-secret=$secret" --env-vars "${env_vars[@]}" -o none
fi

echo "==> Checking https://$host"
"$repo_root/tools/rustingale-mcp/deploy/smoke-test.sh" "https://$host" "$SECRET_FILE"

cat <<EOF

Deployed. Add it to Claude Code with:
  claude mcp add --transport http rustingale-azure https://$host/mcp \\
    --header "X-Internal-Gateway-Secret: \$(cat $SECRET_FILE)"
EOF
