#!/usr/bin/env bash
set -euo pipefail
: "${APP_ID:?}" "${ACR_NAME:?}" "${GITHUB_SHA:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"
url="https://management.azure.com${APP_ID}?api-version=2024-03-01"
server=$(az acr show -n "$ACR_NAME" --query loginServer -o tsv)
current=$(az rest --method get --url "$url")
# Only operate on a dedicated, preconfigured app. Never change unrelated services.
jq -e --arg server "$server" '
  .properties as $p | $p.configuration as $c |
  ($p.template.containers | length == 1) and
  ($p.template.containers[0].name == "api") and
  ($c.activeRevisionsMode == "Single") and
  ($c.ingress.external == true and $c.ingress.allowInsecure != true and $c.ingress.targetPort == 8080) and
  any($c.secrets[]; .name == "api-key") and
  any($c.registries[]; .server == $server and (.identity | length > 0))
' <<<"$current" >/dev/null
az acr login -n "$ACR_NAME"
tag="$server/fraud-api:$GITHUB_SHA"
docker tag fraud:local "$tag"
docker push "$tag"
image=$(docker inspect --format '{{index .RepoDigests 0}}' "$tag")
[[ "$image" == "$server/fraud-api@sha256:"* ]]
suffix="r${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
groq=$(jq 'any(.properties.configuration.secrets[]; .name == "groq-api-key")' <<<"$current")
body=$(jq --argjson groq "$groq" --arg image "$image" --arg suffix "$suffix" '
  if $groq then .containers[0].env += [{"name":"GROQ_API_KEY","secretRef":"groq-api-key"}] else . end |
  .containers[0].image = $image | .revisionSuffix = $suffix | {properties:{template:.}}
' deploy/template.json)
az rest --method patch --url "$url" --body "$body" --output none
name=$(jq -r .name <<<"$current")
host=$(jq -r .properties.configuration.ingress.fqdn <<<"$current")
for i in {1..60}; do
    ready=$(az rest --method get --url "$url" --query properties.latestReadyRevisionName -o tsv)
    if [[ "$ready" == "$name--$suffix" ]]; then
        curl --fail --silent --show-error --retry 4 --max-time 45 "https://$host/ready" |
            jq -e '.status == "ready" and .model_loaded and .pipeline_loaded'
        exit 0
    fi
    sleep 5
done
echo "Revision failed to become ready" >&2
exit 1
