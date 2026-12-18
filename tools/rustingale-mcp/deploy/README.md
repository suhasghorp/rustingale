# Deploying the Rustingale MCP server to Azure

[`azure.sh`](azure.sh) runs the server on Azure Container Apps (Consumption plan) and checks the
result with [`smoke-test.sh`](smoke-test.sh). The same command creates the app and updates it.

```text
MCP client ── HTTPS + X-Internal-Gateway-Secret ──► Azure Container Apps ──► rustingale-mcp
                                                        │ pulls the image
                                                        ▼
                                                  ghcr.io (public)
```

- [Deploy for the first time](#deploy-for-the-first-time)
- [Day-to-day operations](#day-to-day-operations)
- [Manage the secret](#manage-the-secret)
- [Connect a client](#connect-a-client)
- [Troubleshooting](#troubleshooting)

## Deploy for the first time

### 1. Install the tools

You need Docker (running), `git`, `openssl`, `curl`, the [GitHub CLI](https://cli.github.com) and
the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli). The Azure CLI includes
the `containerapp` commands; no extension is needed. The script builds an `amd64` image on Linux.

### 2. Sign in

```bash
az login
az account show --query name -o tsv      # must print the subscription you want to use
az account set --subscription "<name>"   # only if it does not

gh auth login                            # only if you are not signed in
gh auth refresh -h github.com -s write:packages
```

You need the Owner or Contributor role on the subscription. `write:packages` lets `gh` upload the
image.

### 3. Commit your changes

The image is tagged with the current commit, so the script stops if the server or the library
crates have uncommitted changes.

### 4. Run the script

```bash
tools/rustingale-mcp/deploy/azure.sh
```

The first run builds and uploads the image, then **stops with "the image is private"**, because new
GitHub packages start private and Azure downloads the image without signing in.

### 5. Make the image public (once)

Open the package settings page that the script prints. Under **Danger Zone**, choose
**Change visibility**, then **Public**. GitHub does not let you make a public package private again.
The image holds the compiled server and its simulated data, not the secret.

### 6. Run the script again

```bash
tools/rustingale-mcp/deploy/azure.sh
```

This run creates the resource group, the Container Apps environment and the app, then tests the live
server. It ends with the server's address and a command that adds it to Claude Code.

### Settings

Set these environment variables to change the defaults. Use the same values on every run.

| Variable | Default |
| :--- | :--- |
| `RESOURCE_GROUP` | `rustingale-mcp` |
| `LOCATION` | `eastus` |
| `ENV_NAME` | `rustingale-mcp-env` |
| `APP_NAME` | `rustingale-mcp` |
| `IMAGE_REPO` | `ghcr.io/suhasghorp/rustingale-mcp` |
| `SECRET_FILE` | `~/.config/rustingale-mcp/gateway-secret` |

The script fixes these values; edit it to change them:

| Setting | Value | Reason |
| :--- | :--- | :--- |
| Size | 0.5 vCPU, 1 GiB | Handles four maximum-size path downloads at once |
| Replicas | 0 to 1 | Curve IDs are held in memory, so a second replica would not know them. Also limits cost |
| `MCP_MAX_CONCURRENT_JOBS` | 2 | Fits half a CPU |
| `MCP_RATE_LIMIT_RPM` | 120 | Per client address |
| `MCP_ALLOWED_HOSTS` | the app's host name | Requests for any other host get `403` |
| `MCP_PUBLIC_BASE_URL` | the app's address | `simulate_paths` download links start with it |

### Cost

Each subscription gets 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million requests free per
month. At this size that is about 100 running hours. The app stops after about 5 minutes without
requests. On an MSDN subscription, keep the spending limit on: Azure then suspends services when the
monthly credit is used up instead of billing you.

## Day-to-day operations

```bash
# Print the server's address
az containerapp show -g rustingale-mcp -n rustingale-mcp \
  --query properties.configuration.ingress.fqdn -o tsv

# Deploy a new version: commit, then
tools/rustingale-mcp/deploy/azure.sh

# Watch logs (live only; no log history is kept)
az containerapp logs show -g rustingale-mcp -n rustingale-mcp --follow

# Go back to an earlier version that was deployed before
az containerapp update -g rustingale-mcp -n rustingale-mcp \
  --image ghcr.io/suhasghorp/rustingale-mcp:<12-character commit>

# Remove everything from Azure (the image stays on GitHub)
az group delete --name rustingale-mcp
```

## Manage the secret

Every request except `/healthz` must carry this header, or it gets `401`:

```text
X-Internal-Gateway-Secret: <secret>
```

There is one secret, shared by all clients. It cannot be revoked for a single client, and it does not
tell you who made a call. Share it only with people and agents you trust equally.

### Where it is stored

| Place | Purpose |
| :--- | :--- |
| `~/.config/rustingale-mcp/gateway-secret` | Created by the first deployment, readable only by you |
| Container Apps secret `gateway-secret` | Passed to the server as `MCP_GATEWAY_SECRET` |
| Each client | See [Connect a client](#connect-a-client) |

### Rules

- Never commit the secret. Put a variable name in shared config files, not the value.
- Do not paste it into a prompt. Agents need it in their connection settings, not in the chat.
- Prefer a file or an environment variable to a command-line argument, which other users of the
  computer can see in the process list.

### Make it available to clients

The examples below read two environment variables. For the current shell:

```bash
export RUSTINGALE_MCP_URL="https://<your app's address>/mcp"
export RUSTINGALE_MCP_SECRET="$(cat ~/.config/rustingale-mcp/gateway-secret)"
```

Put the same lines in your shell profile to set them for every new terminal. The profile then holds
only the file's path. Programs started from the desktop may not read your shell profile; start them
from a terminal, or use the header file described under
[Claude Desktop, Cursor and other stdio clients](#claude-desktop-cursor-and-other-stdio-clients).

For agents that run elsewhere, put the value in that platform's secret store (GitHub Actions secrets,
Azure Key Vault, Kubernetes secrets and so on) and expose it to the agent as
`RUSTINGALE_MCP_SECRET`.

### Use another computer

Anyone with Contributor access to the app can read the secret from Azure:

```bash
mkdir -p ~/.config/rustingale-mcp
(umask 077; az containerapp secret show -g rustingale-mcp -n rustingale-mcp \
  --secret-name gateway-secret --query value -o tsv > ~/.config/rustingale-mcp/gateway-secret)
```

**Do this before running `azure.sh` on that computer.** Without the file, the script creates a new
secret and every existing client stops working.

### Change the secret

Do this if it leaks, or when someone should lose access:

```bash
rm ~/.config/rustingale-mcp/gateway-secret
tools/rustingale-mcp/deploy/azure.sh
```

The old secret stops working when the new version starts. There is no overlap period, so update every
client straight away: restart those that read the environment variable, and rewrite header files.

## Connect a client

Replace `<address>` with your app's address. The server uses the Streamable HTTP transport at
`/mcp`.

| Client | Where the secret goes | Checked |
| :--- | :--- | :--- |
| [Claude Code](#claude-code) | Environment variable | Vendor docs |
| [Codex CLI](#codex-cli) | Environment variable | Vendor docs |
| [Gemini CLI](#gemini-cli) | Environment variable | Vendor docs |
| [VS Code](#vs-code) | Environment variable or password prompt | Vendor docs |
| [Claude Desktop, Cursor, other stdio clients](#claude-desktop-cursor-and-other-stdio-clients) | Header file | `mcp-remote` 0.19.0 run against this server |
| [Python MCP SDK](#python-mcp-sdk) | Environment variable | `mcp` 2.3.0 run against this server |
| [OpenAI Agents SDK](#openai-agents-sdk) | Environment variable | `openai-agents` 0.28.0 run against this server |
| [claude.ai connectors](#clients-that-cannot-send-this-header) | Needs an approved header name | Not tested |
| [Claude API MCP connector](#clients-that-cannot-send-this-header) | Not supported | Vendor docs |

### Claude Code

```bash
claude mcp add --transport http rustingale-azure https://<address>/mcp \
  --header 'X-Internal-Gateway-Secret: ${RUSTINGALE_MCP_SECRET}'
```

The single quotes matter: they store the variable's name instead of its value. If the variable is not
set when Claude Code starts, it sends the text `${RUSTINGALE_MCP_SECRET}` and the server answers
`401`.

### Codex CLI

`~/.codex/config.toml`. The value is the *name* of the environment variable:

```toml
[mcp_servers.rustingale]
url = "https://<address>/mcp"
env_http_headers = { "X-Internal-Gateway-Secret" = "RUSTINGALE_MCP_SECRET" }
```

### Gemini CLI

`~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "rustingale": {
      "httpUrl": "https://<address>/mcp",
      "headers": { "X-Internal-Gateway-Secret": "${RUSTINGALE_MCP_SECRET}" }
    }
  }
}
```

### VS Code

For Copilot, in `~/.copilot/mcp-config.json` or a workspace `.mcp.json`:

```json
{
  "mcpServers": {
    "rustingale": {
      "type": "http",
      "url": "https://<address>/mcp",
      "headers": { "X-Internal-Gateway-Secret": "${RUSTINGALE_MCP_SECRET}" },
      "tools": ["*"]
    }
  }
}
```

VS Code's own `.vscode/mcp.json` can ask for the secret instead. This does not work with the Copilot
harness, and VS Code's docs say the Local harness that supports it will be removed in February 2027:

```json
{
  "inputs": [
    { "type": "promptString", "id": "rustingale-secret", "description": "Rustingale MCP secret", "password": true }
  ],
  "servers": {
    "rustingale": {
      "type": "http",
      "url": "https://<address>/mcp",
      "headers": { "X-Internal-Gateway-Secret": "${input:rustingale-secret}" }
    }
  }
}
```

### Claude Desktop, Cursor and other stdio clients

[`mcp-remote`](https://github.com/punkpeye/mcp-remote) is a third-party program that connects clients
that start a local command to a remote server. It needs Node.js, and it handles your secret, so the
version is pinned. Write the header to a file:

```bash
(umask 077; printf 'X-Internal-Gateway-Secret: %s\n' \
  "$(cat ~/.config/rustingale-mcp/gateway-secret)" > ~/.config/rustingale-mcp/headers.txt)
```

Then add this to the client's MCP config (Claude Desktop: `claude_desktop_config.json`; Cursor:
`~/.cursor/mcp.json`), with the full path to the file:

```json
{
  "mcpServers": {
    "rustingale": {
      "command": "npx",
      "args": [
        "-y", "mcp-remote@0.19.0", "https://<address>/mcp",
        "--header-file", "/home/you/.config/rustingale-mcp/headers.txt",
        "--no-oauth"
      ]
    }
  }
}
```

Cursor may also accept a remote server with headers directly. Its documentation was not available
when this was written, so that is not covered here.

### Python MCP SDK

For `mcp` version 2:

```python
import asyncio
import os

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main():
    headers = {"X-Internal-Gateway-Secret": os.environ["RUSTINGALE_MCP_SECRET"]}
    async with httpx2.AsyncClient(headers=headers, timeout=120) as http:
        async with streamable_http_client(
            os.environ["RUSTINGALE_MCP_URL"], http_client=http
        ) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                print([tool.name for tool in (await session.list_tools()).tools])


asyncio.run(main())
```

### OpenAI Agents SDK

```python
import os

from agents.mcp import MCPServerStreamableHttp

server = MCPServerStreamableHttp(
    name="rustingale",
    params={
        "url": os.environ["RUSTINGALE_MCP_URL"],
        "headers": {"X-Internal-Gateway-Secret": os.environ["RUSTINGALE_MCP_SECRET"]},
        "timeout": 120,
    },
)
# Use it with "async with server:" and pass it to Agent(mcp_servers=[server]).
```

### Clients that cannot send this header

- **claude.ai connectors** can send an API key in a custom header, but only under a name that
  Anthropic has approved. If adding the connector fails with that error, ask their support to approve
  `X-Internal-Gateway-Secret`.
- **The Claude API MCP connector** documents only `authorization_token`, not custom headers.

Supporting these would mean changing the server to also accept `Authorization: Bearer <secret>`.

## Troubleshooting

| Symptom | Cause and fix |
| :--- | :--- |
| `401` | The header is missing or wrong. Check that the client can see `RUSTINGALE_MCP_SECRET`, and that the secret was not changed |
| `403` | The request used a host name other than the app's own |
| `429` | More than 120 requests a minute. Wait, or raise `MCP_RATE_LIMIT_RPM` |
| First call is slow or times out | The app was stopped and is starting. Try again |
| A curve ID is not found | The app restarted, or the curve is over 30 minutes old. Bootstrap it again |
| A download link gives `401` in a browser | Browsers do not send the header. Use `curl` as below |
| `az login` is refused or shows the wrong subscription | Sign in with `az login --tenant <tenant ID>`, then `az account set` |

Download a `simulate_paths` file without putting the secret in the process list (the header file is
the one made for `mcp-remote`):

```bash
curl -fH @"$HOME/.config/rustingale-mcp/headers.txt" -o paths.csv "<download link>"
```

Test a deployed server at any time:

```bash
tools/rustingale-mcp/deploy/smoke-test.sh https://<address> ~/.config/rustingale-mcp/gateway-secret
```
