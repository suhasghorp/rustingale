#!/usr/bin/env bash
# Checks a running server: smoke-test.sh BASE_URL SECRET_FILE
set -euo pipefail

base=${1:?base URL}
secret_file=${2:?secret file}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# A header file keeps the secret out of the process list.
(umask 077; printf 'X-Internal-Gateway-Secret: %s\n' "$(<"$secret_file")" > "$work/auth")

fail() { echo "FAIL: $*" >&2; exit 1; }

# post BODY [curl args...]: prints the HTTP status, leaves the response in $work/out
post() {
    local body=$1; shift
    curl -sS --max-time 120 -o "$work/out" -w '%{http_code}' "$base/mcp" "$@" \
        -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
        --data "$body"
}

# The first request may have to start a replica.
curl -fsS --retry 12 --retry-delay 5 --retry-all-errors --max-time 60 -o /dev/null "$base/healthz" \
    || fail "/healthz"
echo "ok  /healthz"

list='{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
status=$(post "$list")
[[ $status == 401 ]] || fail "request without the secret returned $status, expected 401"
echo "ok  request without the secret is rejected"

status=$(post "$list" -H "@$work/auth")
[[ $status == 200 ]] && grep -q '"execute_tool"' "$work/out" \
    || fail "tools/list returned $status: $(head -c 400 "$work/out")"
echo "ok  tools/list"

call='{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"execute_tool","arguments":{"name":"price_vanilla_option","arguments":{"spot":100,"strike":100,"evaluation_date":"2025-01-15","expiry_date":"2026-01-15","rate_decimal":0.05,"dividend_yield_decimal":0.0,"vol_decimal":0.2,"option_type":"call","exercise":"european"}}}}'
status=$(post "$call" -H "@$work/auth")
# Black-Scholes value of this option: 10.4506
[[ $status == 200 ]] && grep -q '10\.45' "$work/out" \
    || fail "option pricing returned $status: $(head -c 600 "$work/out")"
echo "ok  price_vanilla_option"
