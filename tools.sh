#!/bin/sh
# The agent's only door to the system: status and controller, for its own run.
cd "$(dirname "$0")" || exit 1
case "$1" in
  status|controller) ;;
  *) echo "allowed: tools.sh status ... | tools.sh controller ..." >&2; exit 2 ;;
esac
module="$1"; shift
exec uv run --quiet python -m "agentic_inference_tuning.$module" "$@" --run "$AGENT_RUN"
