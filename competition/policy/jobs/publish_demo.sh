#!/usr/bin/env bash
# Build the demo's policy file from the held-out CMS specs and deploy the live demo (vLLM endpoint and Gradio front
# end) to Modal. From the root of the checkout, with .env providing the Modal token, POLICY_DEMO_API_KEY and
# POLICY_DEMO_BASE_URL. `modal` comes from PATH, or from uvx when it is not installed:
#   competition/policy/jobs/publish_demo.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
set -a; . "$ROOT/.env"; set +a
MODAL=(modal)
command -v modal > /dev/null || MODAL=(uvx --quiet --python 3.12 modal)
(cd "$ROOT/competition/policy" && PYTHONPATH=. python3 demo/build_data.py)
cd "$ROOT" && "${MODAL[@]}" deploy competition/policy/jobs/demo_modal.py
