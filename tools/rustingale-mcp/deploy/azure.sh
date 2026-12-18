#!/usr/bin/env bash
# Deploys the rustingale MCP server to Azure Container Apps (Consumption plan). See README.md.
#
#   az login                                      # once
#   gh auth refresh -h github.com -s write:packages  # once, to push to ghcr.io
#   tools/rustingale-mcp/deploy/azure.sh          # create or update
#
# The image is public on ghcr.io. Callers need an API key (see keys.sh) or the gateway secret, which
# is kept in ~/.config/rustingale-mcp/gateway-secret and in a Container Apps secret.
# Set WHAT_IF=1 to print the changes to the app and its storage without making them.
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
for provider in Microsoft.App Microsoft.OperationalInsights Microsoft.Storage; do
    az provider register --namespace "$provider" --wait
done
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" -o none
if ! az containerapp env show -g "$RESOURCE_GROUP" -n "$ENV_NAME" -o none 2>/dev/null; then
    # No Log Analytics workspace: 'az containerapp logs show' still streams live logs.
    az containerapp env create -g "$RESOURCE_GROUP" -n "$ENV_NAME" -l "$LOCATION" \
        --logs-destination none -o none
fi
# Keep the API keys that keys.sh added. Stop on any error here: a wrong guess would delete them.
api_keys='[]'
apps=$(az containerapp list -g "$RESOURCE_GROUP" --query "[?name=='$APP_NAME'].name" -o tsv)
if [[ -n $apps ]]; then
    secrets=$(az containerapp secret list -g "$RESOURCE_GROUP" -n "$APP_NAME" --query '[].name' -o tsv)
    if grep -qx api-keys <<<"$secrets"; then
        api_keys=$(az containerapp secret show -g "$RESOURCE_GROUP" -n "$APP_NAME" \
            --secret-name api-keys --query value -o tsv)
    fi
fi
jq -e 'type == "array"' <<<"$api_keys" >/dev/null || die "the stored API key list is damaged"

# A file keeps the secrets out of the process list.
(umask 077; jq -n --arg env "$ENV_NAME" --arg app "$APP_NAME" --arg image "$image" \
    --arg suffix "r$(date +%s)" --rawfile secret "$SECRET_FILE" --arg keys "$api_keys" '{
        environmentName: {value: $env}, appName: {value: $app}, image: {value: $image},
        revisionSuffix: {value: $suffix}, gatewaySecret: {value: ($secret | rtrimstr("\n"))},
        apiKeys: {value: $keys}
    }' > "$work/parameters.json")
deployment=(-g "$RESOURCE_GROUP" --name "$APP_NAME" -f tools/rustingale-mcp/deploy/app.bicep
    -p "@$work/parameters.json")
if [[ -n ${WHAT_IF:-} ]]; then
    az deployment group what-if "${deployment[@]}"
    exit
fi

echo "==> Deploying"
host=$(az deployment group create "${deployment[@]}" --query properties.outputs.host.value -o tsv)

echo "==> Checking https://$host"
"$repo_root/tools/rustingale-mcp/deploy/smoke-test.sh" "https://$host" "$SECRET_FILE"

cat <<EOF

Deployed: https://$host/mcp
Create a key for each user or agent with:
  tools/rustingale-mcp/deploy/keys.sh add alice@example.com
EOF
