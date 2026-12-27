#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Build the image locally. Compose users do not need this script:
docker compose -p local-rag-mcp -f docker-compose.yml up -d --build
