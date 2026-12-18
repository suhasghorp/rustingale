# Deploying the Rustingale MCP server to Azure

[`azure.sh`](azure.sh) runs the server on Azure Container Apps (Consumption plan) and checks the
result with [`smoke-test.sh`](smoke-test.sh). The same command creates the app and updates it.
[`keys.sh`](keys.sh) gives each user or agent their own key.

```text
MCP client ── HTTPS + Authorization: Bearer <key> ──► Azure Container Apps ──► rustingale-mcp
                                                         │                  │
                                          pulls the image│                  │daily usage counts
                                                         ▼                  ▼
                                                 ghcr.io (public)      Azure file share
```

- [Deploy for the first time](#deploy-for-the-first-time)
- [Day-to-day operations](#day-to-day-operations)
- [Give users access](#give-users-access)
- [The gateway secret](#the-gateway-secret)
- [Connect a client](#connect-a-client)
- [Troubleshooting](#troubleshooting)

## Deploy for the first time

### 1. Install the tools

You need Docker (running), `git`, `openssl`, `curl`, `jq`, the [GitHub CLI](https://cli.github.com) and
the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli). The Azure CLI includes
the `containerapp` commands; no extension is needed. It downloads its Bicep compiler when first used. The script builds an `amd64` image on Linux.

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

This run creates the resource group, the Container Apps environment, a storage account and the app
(see [`app.bicep`](app.bicep)), then tests the live server and prints its address.

To see what a later run would change in the app and its storage, use `WHAT_IF=1`. It still builds and
uploads the image.

### 7. Create a key for each user

```bash
tools/rustingale-mcp/deploy/keys.sh add alice@example.com
```

See [Give users access](#give-users-access).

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

These values are set in [`app.bicep`](app.bicep):

| Setting | Value | Reason |
| :--- | :--- | :--- |
| Size | 0.5 vCPU, 1 GiB | Handles four maximum-size path downloads at once |
| Replicas | 0 to 1 | Curve IDs are held in memory, so a second replica would not know them. Also limits cost |
| `MCP_MAX_CONCURRENT_JOBS` | 2 | Fits half a CPU |
| `MCP_RATE_LIMIT_RPM` | 120 | Per client address, on top of the limits of each key |
| `MCP_USAGE_FILE` | `/data/usage.json` | Daily counts, on a file share so that they survive restarts |
| `MCP_ALLOWED_HOSTS` | the app's host name | Requests for any other host get `403` |
| `MCP_PUBLIC_BASE_URL` | the app's address | `simulate_paths` download links start with it |

### Cost

Each subscription gets 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million requests free per
month. At this size that is about 100 running hours. The app stops after about 5 minutes without
requests. On an MSDN subscription, keep the spending limit on: Azure then suspends services when the
monthly credit is used up instead of billing you. The 1 GiB file share holds one small file and should
cost very little.

Azure charges for the time the server runs, not for each call. Call limits share the server fairly;
the single replica is what caps the cost.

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

## Give users access

Every request except `/healthz` needs a key, or it gets `401`:

```text
Authorization: Bearer <key>
```

You create a key for each person or agent and send it to them. There is no sign-up page.

```bash
cd tools/rustingale-mcp/deploy
./keys.sh add alice@example.com                                   # default limits
./keys.sh add bob@example.com --per-minute 60 --per-day 2000
./keys.sh list
./keys.sh replace alice@example.com     # new key, same limits: for a lost or leaked key
./keys.sh revoke bob@example.com
```

`add` and `replace` print the key once. Azure stores only its hash, so a lost key has to be replaced.
Send it through a password manager share or a one-time secret link, not plain email or chat. The name
does not have to be an email address; `alice-laptop` or `nightly-report` also work, and each name has
its own limits.

**Each change restarts the server**, which clears cached curve IDs for everyone. The old key stops
working when the new revision has taken over. Do not run `keys.sh` twice at the same time or during
`azure.sh`: one change could overwrite the other.

### Limits

| Limit | Default | Counts |
| :--- | :--- | :--- |
| Per minute | 30 | Every request, including connecting and listing tools |
| Per day (UTC) | 500 | Calculations: every tool call except `search_tools` and `describe_tool`, and downloads. Failed calls count too |
| Running at once | 1 | Calculations. Further ones wait their turn |

Over a limit, the server answers `429` with a message and a `Retry-After` header. Replacing a key does
not reset the day's count.

### Personal data

User names appear in the Container Apps secret, in the server's live logs and in the usage file, which
holds only the current day. Revoking a key removes the name from the secret; the usage file drops it
at the first calculation of the next day.

## The gateway secret

The first deployment also creates one secret for you, the owner. It is sent in a different header, and
the limits per user do not apply to it:

```text
X-Internal-Gateway-Secret: <secret>
```

`smoke-test.sh` uses it. Keep it to yourself and give others keys instead: it cannot be revoked for
one person, and the logs do not show who used it.

### Where it is stored

| Place | Purpose |
| :--- | :--- |
| `~/.config/rustingale-mcp/gateway-secret` | Created by the first deployment, readable only by you |
| Container Apps secret `gateway-secret` | Passed to the server as `MCP_GATEWAY_SECRET` |

### Use another computer

Anyone with Contributor access to the app can read the secret from Azure:

```bash
mkdir -p ~/.config/rustingale-mcp
(umask 077; az containerapp secret show -g rustingale-mcp -n rustingale-mcp \
  --secret-name gateway-secret --query value -o tsv > ~/.config/rustingale-mcp/gateway-secret)
```

**Do this before running `azure.sh` on that computer.** Without the file, the script creates a new
secret and clients that use the old one stop working. API keys are not affected.

### Change the secret

Do this if it leaks:

```bash
rm ~/.config/rustingale-mcp/gateway-secret
tools/rustingale-mcp/deploy/azure.sh
```

The old secret stops working when the new version starts.

## Connect a client

Replace `<address>` with your app's address. The server uses the Streamable HTTP transport at
`/mcp`.

First [save your key](#save-your-key), then follow the steps for your client. In the file paths below,
`~` is your home folder: on Windows, `C:\Users\<you>` (`%USERPROFILE%`).

### Save your key

Most examples read the key from an environment variable named `RUSTINGALE_MCP_KEY`.

**macOS and Linux** (on macOS, use `~/.zshrc` instead of `~/.bashrc`). This saves the key in a file
that only you can read, and loads it in every new terminal:

```bash
mkdir -p ~/.config/rustingale-mcp
(umask 077; printf 'Key: '; read -rs key && printf '%s\n' "$key" > ~/.config/rustingale-mcp/key)
echo 'export RUSTINGALE_MCP_KEY="$(cat ~/.config/rustingale-mcp/key)"' >> ~/.bashrc
```

Open a new terminal and start the client from it. Programs started from the desktop may not read your
shell profile; for those, use the header file under
[Claude Desktop, Cursor and other stdio clients](#claude-desktop-cursor-and-other-stdio-clients).

**Windows**. Run this in PowerShell, not Command Prompt, and paste the key when asked. It saves the key
as an environment variable for your Windows account:

```powershell
$secure = Read-Host 'Key' -AsSecureString
$env:RUSTINGALE_MCP_KEY = [Net.NetworkCredential]::new('', $secure).Password
[Environment]::SetEnvironmentVariable('RUSTINGALE_MCP_KEY', $env:RUSTINGALE_MCP_KEY, 'User')
$env:RUSTINGALE_MCP_KEY.Length    # should print 68
```

Programs read the variable when they start, so close and reopen your terminal, editor and client. If
an app still does not see it, sign out of Windows and in again. Windows keeps the key unencrypted in
your account's settings, where any program you run can read it. To remove it:

```powershell
[Environment]::SetEnvironmentVariable('RUSTINGALE_MCP_KEY', $null, 'User')
```

If your client runs inside WSL, follow the Linux steps in the WSL terminal instead. WSL does not see
this Windows variable.

**On every system:**

- Never commit a key or paste it into a prompt. Put the variable's name in shared config files.
- For agents that run elsewhere, keep the key in that platform's secret store (GitHub Actions secrets,
  Azure Key Vault, Kubernetes secrets) and expose it as `RUSTINGALE_MCP_KEY`.

| Client | Where the key goes | Checked |
| :--- | :--- | :--- |
| [Claude Code](#claude-code) | Environment variable | Vendor docs |
| [Codex CLI](#codex-cli) | Environment variable | Vendor docs |
| [Gemini CLI](#gemini-cli) | Environment variable | Vendor docs |
| [VS Code](#vs-code) | Environment variable or password prompt | Vendor docs |
| [Claude Desktop, Cursor, other stdio clients](#claude-desktop-cursor-and-other-stdio-clients) | Header file | `mcp-remote` 0.19.0 run against this server |
| [Python MCP SDK](#python-mcp-sdk) | Environment variable | `mcp` 2.3.0 run against this server |
| [OpenAI Agents SDK](#openai-agents-sdk) | Environment variable | `openai-agents` 0.28.0 run against this server |
| [Claude API MCP connector](#claude-api-mcp-connector) | `authorization_token` in the request | Vendor docs |
| [claude.ai connectors](#claudeai-connectors) | "API key" sign-in | Not tested |

### Claude Code

macOS and Linux:

```bash
claude mcp add --transport http rustingale-azure https://<address>/mcp \
  --header 'Authorization: Bearer ${RUSTINGALE_MCP_KEY}'
```

Windows, in PowerShell. The command is the same, on one line:

```powershell
claude mcp add --transport http rustingale-azure https://<address>/mcp --header 'Authorization: Bearer ${RUSTINGALE_MCP_KEY}'
```

The single quotes matter: they store the variable's name instead of its value. (Command Prompt does not
understand single quotes; use PowerShell.) If the variable is not
set when Claude Code starts, it sends the text `${RUSTINGALE_MCP_KEY}` and the server answers
`401`.

### Codex CLI

`~/.codex/config.toml`. The value is the *name* of the environment variable:

```toml
[mcp_servers.rustingale]
url = "https://<address>/mcp"
bearer_token_env_var = "RUSTINGALE_MCP_KEY"
```

### Gemini CLI

`~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "rustingale": {
      "httpUrl": "https://<address>/mcp",
      "headers": { "Authorization": "Bearer ${RUSTINGALE_MCP_KEY}" }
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
      "headers": { "Authorization": "Bearer ${RUSTINGALE_MCP_KEY}" },
      "tools": ["*"]
    }
  }
}
```

VS Code's own `.vscode/mcp.json` can ask for the key instead. This does not work with the Copilot
harness, and VS Code's docs say the Local harness that supports it will be removed in February 2027:

```json
{
  "inputs": [
    { "type": "promptString", "id": "rustingale-key", "description": "Rustingale MCP key", "password": true }
  ],
  "servers": {
    "rustingale": {
      "type": "http",
      "url": "https://<address>/mcp",
      "headers": { "Authorization": "Bearer ${input:rustingale-key}" }
    }
  }
}
```

### Claude Desktop, Cursor and other stdio clients

[`mcp-remote`](https://github.com/punkpeye/mcp-remote) is a third-party program that connects clients
that start a local command to a remote server. It needs Node.js, and it handles your key, so the
version is pinned.

**1. Write the header to a file.** macOS and Linux:

```bash
(umask 077; printf 'Authorization: Bearer %s\n' \
  "$(cat ~/.config/rustingale-mcp/key)" > ~/.config/rustingale-mcp/headers.txt)
```

Windows, in PowerShell:

```powershell
$dir = "$env:USERPROFILE\.config\rustingale-mcp"
New-Item -ItemType Directory -Force $dir | Out-Null
"Authorization: Bearer $env:RUSTINGALE_MCP_KEY" | Set-Content -Encoding ascii "$dir\headers.txt"
```

**2. Open the client's MCP config.**

| Client | macOS | Windows |
| :--- | :--- | :--- |
| Claude Desktop | `~/Library/Application Support/Claude/claude_desktop_config.json` | `%APPDATA%\Claude\claude_desktop_config.json` |
| Cursor | `~/.cursor/mcp.json` | `%USERPROFILE%\.cursor\mcp.json` |

**3. Add the server**, with the full path to the header file. macOS and Linux:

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

Windows. Use forward slashes in the path, because a single backslash is not valid in JSON:

```json
{
  "mcpServers": {
    "rustingale": {
      "command": "npx",
      "args": [
        "-y", "mcp-remote@0.19.0", "https://<address>/mcp",
        "--header-file", "C:/Users/you/.config/rustingale-mcp/headers.txt",
        "--no-oauth"
      ]
    }
  }
}
```

If the client's log says that `npx` cannot be found or started, set `"command"` to `"cmd"` and put
`"/c", "npx",` at the start of `"args"`.

**If your Windows user name contains a space**, the path above can be split in two, because some
clients do not quote arguments. Pass the key through `env` instead, without a space after the colon.
The config file then holds the key itself, so do not share it:

```json
{
  "mcpServers": {
    "rustingale": {
      "command": "npx",
      "args": [
        "-y", "mcp-remote@0.19.0", "https://<address>/mcp",
        "--header", "Authorization:${AUTH_HEADER}",
        "--no-oauth"
      ],
      "env": { "AUTH_HEADER": "Bearer <key>" }
    }
  }
}
```

**4. Quit the client completely and start it again.** On Windows, closing Claude Desktop's window can
leave it running; quit it from its icon near the clock.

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
    headers = {"Authorization": f"Bearer {os.environ['RUSTINGALE_MCP_KEY']}"}
    async with httpx2.AsyncClient(headers=headers, timeout=120) as http:
        async with streamable_http_client(
            "https://<address>/mcp", http_client=http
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
        "url": "https://<address>/mcp",
        "headers": {"Authorization": f"Bearer {os.environ['RUSTINGALE_MCP_KEY']}"},
        "timeout": 120,
    },
)
# Use it with "async with server:" and pass it to Agent(mcp_servers=[server]).
```

### Claude API MCP connector

Put the key in the server's `authorization_token`; the API sends it as a bearer token:

```json
{ "type": "url", "url": "https://<address>/mcp", "name": "rustingale", "authorization_token": "<key>" }
```

### claude.ai connectors

Add a custom connector, choose **API key** and paste the key. It must be sent as
`Authorization: Bearer <key>`. This has not been tested.

## Troubleshooting

| Symptom | Cause and fix |
| :--- | :--- |
| `401` | The key is missing, wrong, replaced or revoked. Check that the client can see `RUSTINGALE_MCP_KEY`: open a new terminal, and run `echo ${#RUSTINGALE_MCP_KEY}` (macOS, Linux) or `$env:RUSTINGALE_MCP_KEY.Length` (PowerShell). It should print 68 |
| `403` | The request used a host name other than the app's own |
| `429` | Over a limit; the message says which, except for the 120 requests a minute per address. Wait, or create the key again with higher limits |
| The app does not start after a change to the keys | The key list is invalid. The log says why |
| First call is slow or times out | The app was stopped and is starting. Try again |
| A curve ID is not found | The app restarted, or the curve is over 30 minutes old. Bootstrap it again |
| A download link gives `401` in a browser | Browsers do not send the header. Use `curl` as below |
| `az login` is refused or shows the wrong subscription | Sign in with `az login --tenant <tenant ID>`, then `az account set` |

Download a `simulate_paths` file without putting the key in the process list (the header file is
the one made for `mcp-remote`):

```bash
curl -fH @"$HOME/.config/rustingale-mcp/headers.txt" -o paths.csv "<download link>"
```

On Windows, in PowerShell. Type `curl.exe`, because `curl` can be a different command there:

```powershell
curl.exe -f -H "@$env:USERPROFILE\.config\rustingale-mcp\headers.txt" -o paths.csv "<download link>"
```

Test a deployed server at any time (for the owner; on Windows, run the scripts in this folder in WSL):

```bash
tools/rustingale-mcp/deploy/smoke-test.sh https://<address> ~/.config/rustingale-mcp/gateway-secret
```
