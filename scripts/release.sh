suffix="r${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"

az extension add --name containerapp --upgrade

az containerapp update \
  --name ca-fraud-api \
  --resource-group rg-fraud-demo \
  --image "$image" \
  --revision-suffix "$suffix" \
  --only-show-errors \
  --output none

expected_revision="ca-fraud-api--${suffix}"

for i in {1..60}; do
    latest=$(az containerapp show \
      --name ca-fraud-api \
      --resource-group rg-fraud-demo \
      --query properties.latestRevisionName \
      --output tsv)

    if [[ "$latest" == "$expected_revision" ]]; then
        state=$(az containerapp revision show \
          --name ca-fraud-api \
          --resource-group rg-fraud-demo \
          --revision "$latest" \
          --query "properties.{health:healthState,provisioning:provisioningState,running:runningState}" \
          --output json)

        if jq -e '
          .health == "Healthy" and
          .provisioning == "Provisioned" and
          .running == "Running"
        ' <<<"$state" >/dev/null; then
            curl --fail --silent --show-error --retry 4 --max-time 45 \
              "https://ca-fraud-api.kindrock-8e7ec612.centralindia.azurecontainerapps.io/ready" |
              jq -e '.status == "ready" and .model_loaded and .pipeline_loaded'
            exit 0
        fi
    fi

    sleep 5
done

echo "Deployment verification failed. Latest revision: $latest" >&2
exit 1
