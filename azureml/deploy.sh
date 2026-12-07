#!/usr/bin/env bash
# Create (or update) the RMBG endpoint + "blue" deployment on Azure ML.
#
# Run in Azure Cloud Shell (Bash) with endpoint.yml and deployment.yml next to this script:
#   bash deploy.sh
#
# Prerequisites (one-time, already done): resource group, ACR with the image pushed,
# Azure ML workspace, model rmbg-2:1 registered, enough VM quota.
# Takes ~10-20 min. Remember to run teardown.sh when you're done (the VM is billed hourly).
set -euo pipefail

RESOURCE_GROUP="rmbg"
WORKSPACE="mlw-rmbg"
ENDPOINT="rmbg-ab12"      # must match endpoint.yml and deployment.yml
DEPLOYMENT="blue"         # must match deployment.yml

cd "$(dirname "$0")"
az extension add -n ml --only-show-errors 2>/dev/null || true
az configure --defaults group="$RESOURCE_GROUP" workspace="$WORKSPACE"

echo "== Endpoint $ENDPOINT"
if az ml online-endpoint show -n "$ENDPOINT" >/dev/null 2>&1; then
  echo "Already exists, skipping."
else
  az ml online-endpoint create -f endpoint.yml
fi

echo "== Deployment $DEPLOYMENT (this is the slow part)"
if az ml online-deployment show -n "$DEPLOYMENT" -e "$ENDPOINT" >/dev/null 2>&1; then
  az ml online-deployment update -f deployment.yml
else
  az ml online-deployment create -f deployment.yml --all-traffic
fi

URI=$(az ml online-endpoint show -n "$ENDPOINT" --query scoring_uri -o tsv)
echo
echo "Done. Scoring URI: $URI"
echo "Get the key with:  az ml online-endpoint get-credentials -n $ENDPOINT --query primaryKey -o tsv"
echo "Test from your PC: python scripts/try_api.py samples/cats.jpg --url $URI --key <key>"
