#!/usr/bin/env bash
# Delete the endpoint (and its deployments) so the VM stops costing money.
# The image in ACR and the registered model are kept, so deploy.sh can bring it back.
#
#   bash teardown.sh
set -euo pipefail

RESOURCE_GROUP="rmbg"
WORKSPACE="mlw-rmbg"
ENDPOINT="rmbg-ab12"

az configure --defaults group="$RESOURCE_GROUP" workspace="$WORKSPACE"
az ml online-endpoint delete -n "$ENDPOINT" --yes
echo "Endpoint $ENDPOINT deleted."
