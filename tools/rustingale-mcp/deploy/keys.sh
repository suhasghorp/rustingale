#!/usr/bin/env bash
# Manages the API keys of a deployed server.
#
#   keys.sh add USER [--per-minute N] [--per-day N]   create a key and print it once
#   keys.sh replace USER                              new key, same limits; the old one stops working
#   keys.sh revoke USER
#   keys.sh list
#
# USER is usually an email address. Azure stores only a hash of each key. Every change restarts the
# server, which clears cached curve IDs.
set -euo pipefail

RESOURCE_GROUP=${RESOURCE_GROUP:-rustingale-mcp}
APP_NAME=${APP_NAME:-rustingale-mcp}

die() { echo "error: $*" >&2; exit 1; }
usage() { sed -n '2,10s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit "${1:-0}"; }

command=${1:-}
case $command in
    add | replace | revoke) user=${2:-}; [[ -n $user ]] || usage 1; shift 2 ;;
    list) shift ;;
    -h | --help) usage ;;
    *) usage 1 ;;
esac

per_minute=30
per_day=500
while (($#)); do
    [[ $command == add && ${2:-} =~ ^[1-9][0-9]{0,6}$ ]] || usage 1
    case $1 in
        --per-minute) per_minute=$2 ;;
        --per-day) per_day=$2 ;;
        *) usage 1 ;;
    esac
    shift 2
done

if [[ $command != list ]]; then
    user=${user,,}
    [[ $user =~ ^[a-z0-9._%+@-]{1,100}$ ]] || die "USER may contain letters, digits and . _ % + @ -"
fi

app=(-g "$RESOURCE_GROUP" -n "$APP_NAME")
keys=$(az containerapp secret show "${app[@]}" --secret-name api-keys --query value -o tsv) \
    || die "cannot read the keys. Sign in with 'az login', and deploy with azure.sh first"
jq -e 'type == "array"' <<<"$keys" >/dev/null || die "the stored key list is damaged"
exists() { jq -e --arg user "$user" 'any(.[]; .user == $user)' <<<"$keys" >/dev/null; }

save() {
    az containerapp secret set "${app[@]}" --secrets "api-keys=$1" -o none
    # Secrets are read when a revision starts.
    az containerapp update "${app[@]}" --revision-suffix "k$(date +%s)" -o none
}
new_key() {
    key="rgl_$(openssl rand -hex 32)"
    hash=$(printf %s "$key" | sha256sum | cut -d' ' -f1)
}
print_key() {
    echo
    echo "Key for $user (shown only now; send it privately):"
    echo "$key"
}

case $command in
    list)
        jq -r '["USER", "PER MINUTE", "PER DAY"], (.[] | [.user, .per_minute, .per_day]) | @tsv' \
            <<<"$keys" | column -t -s $'\t'
        ;;
    add)
        ! exists || die "$user already has a key; use 'replace' or 'revoke'"
        new_key
        save "$(jq -c --arg user "$user" --arg hash "$hash" \
            --argjson minute "$per_minute" --argjson day "$per_day" \
            '. + [{user: $user, sha256: $hash, per_minute: $minute, per_day: $day}]' <<<"$keys")"
        print_key
        ;;
    replace)
        exists || die "$user has no key"
        new_key
        save "$(jq -c --arg user "$user" --arg hash "$hash" \
            'map(if .user == $user then .sha256 = $hash else . end)' <<<"$keys")"
        print_key
        ;;
    revoke)
        exists || die "$user has no key"
        save "$(jq -c --arg user "$user" 'map(select(.user != $user))' <<<"$keys")"
        echo "Revoked the key of $user"
        ;;
esac
