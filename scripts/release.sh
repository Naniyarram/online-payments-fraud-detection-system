#!/usr/bin/env bash
set -euo pipefail
: "${APP_ID:?}" "${ACR_NAME:?}" "${GITHUB_SHA:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"

fail() { echo "::error::$*" >&2; exit 1; }

# Check the OIDC session and target before publishing or changing the app.
subscription=$(az account show --query id -o tsv)
target="/subscriptions/$subscription/resourceGroups/rg-fraud-demo/providers/Microsoft.App/containerApps/ca-fraud-api"
[[ "${APP_ID,,}" == "${target,,}" ]] || fail "Unexpected subscription, resource group or Container App."
server=$(az acr show -n "$ACR_NAME" --query loginServer -o tsv)
[[ "$server" == acrfraudb8d732f.azurecr.io ]] || fail "Unexpected production registry."
base="https://management.azure.com$APP_ID"
version="api-version=2024-03-01"
url="$base?$version"
current=$(az rest --method get --url "$url")
jq -e --arg server "$server" '
  .properties as $p | $p.configuration as $c |
  (.identity.userAssignedIdentities | keys | map(ascii_downcase)) as $identities |
  ($p.template.containers | map(.name) == ["api"]) and
  any($p.template.containers[0].env[]; .name == "API_KEY" and .secretRef == "api-key") and
  any($p.template.containers[0].env[]; .name == "GROQ_API_KEY" and .secretRef == "groq-api-key") and
  ($c.activeRevisionsMode == "Single") and
  ($c.ingress.external and $c.ingress.allowInsecure != true and $c.ingress.targetPort == 8080) and
  any($c.registries[];
    ((.identity // "") | ascii_downcase) as $id |
    .server == $server and ($id | endswith("/id-fraud-acrpull")) and
    ($identities | index($id) != null)) and
  any($c.secrets[]; .name == "api-key") and any($c.secrets[]; .name == "groq-api-key")
' <<<"$current" >/dev/null || fail "Check the api container, Single mode, HTTPS ingress, pull identity and both app secrets."
host=$(jq -er '.properties.configuration.ingress.fqdn' <<<"$current")

# Publish the image loaded from the verify job, then pin its registry digest.
az acr login -n "$ACR_NAME"
tag="$server/fraud-api:$GITHUB_SHA"
docker tag fraud:local "$tag"
docker push "$tag"
digest=$(az acr repository show -n "$ACR_NAME" --image "fraud-api:$GITHUB_SHA" --query digest -o tsv)
[[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || fail "Missing ACR digest for $tag."
image="$server/fraud-api@$digest"
docker image inspect "$tag" --format '{{json .RepoDigests}}' |
  jq -e --arg image "$image" 'index($image) != null' >/dev/null ||
  fail "ACR digest does not match the pushed image."

suffix="r${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
body=$(jq --arg image "$image" --arg suffix "$suffix" '
  .containers[0].image = $image |
  .containers[0].env += [{"name":"GROQ_API_KEY","secretRef":"groq-api-key"}] |
  .revisionSuffix = $suffix | {properties:{template:.}}
' deploy/template.json)
echo "Deploying $image with requested suffix $suffix"
az rest --method patch --url "$url" --body "$body" --output none

probe() {
  local response
  response=$(curl --silent --show-error --max-time 20 --write-out '%{http_code}' "https://$host/$1") || return 1
  if [[ "${response: -3}" != 200 ]] || ! jq -e "$2" <<<"${response%???}" >/dev/null; then
    echo "/$1 failed validation (HTTP ${response: -3})." >&2
    return 1
  fi
}

# Match the serving revision by digest. Azure can report a stable name and no ready name.
for attempt in {1..60}; do
  app=$(az rest --method get --url "$url")
  latest=$(jq -er '.properties.latestRevisionName' <<<"$app")
  state=$(jq -r '.properties.provisioningState' <<<"$app")
  [[ "$state" != Failed ]] || fail "Azure provisioning failed for $latest."
  revisions=$(az rest --method get --url "$base/revisions?$version")
  summary=$(jq -c --arg latest "$latest" '
    .value[] | select(.name == $latest) | .properties |
    {active,trafficWeight,provisioningState,healthState,runningState,image:.template.containers[0].image}
  ' <<<"$revisions")
  echo "Check $attempt: $latest ($state) $summary"
  # An HTTP request also wakes a revision scaled to zero.
  if [[ "$state" == Succeeded && -n "$summary" ]] &&
     jq -e --arg image "$image" '.image == $image and .active and .trafficWeight == 100' <<<"$summary" >/dev/null &&
     probe ready '.status == "ready" and .model_loaded == true and .pipeline_loaded == true and .threshold == 0.35 and .features == 38' &&
     probe health '.status == "healthy"' &&
     jq -e '.provisioningState == "Provisioned" and .healthState == "Healthy" and .runningState == "Running"' <<<"$summary" >/dev/null; then
    echo "Verified $latest serving $image with HTTP 200 on /ready and /health."
    exit 0
  fi
  sleep 5
done
fail "Timed out verifying $image on $latest. Check revision state, traffic and HTTPS probes."
