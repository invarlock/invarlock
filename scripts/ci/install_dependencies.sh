#!/usr/bin/env bash
# Install the locked dependencies for a standard CI job before building its wheel.
set -euo pipefail

profile=$1
tag=$2
locks=requirements/workflows

if [[ $profile == shard ]]; then
    profile=full
    case "$SHARD" in
        core|core-capacity|core-reporting|core-evidence|judge-offline|\
        examples-comparisons|examples-parity|examples-journeys|examples-judge|\
        examples-judge-review|examples-judge-priority|support)
            profile=suite ;;
        evidence-replay)
            if [[ $tag == py313 ]]; then
                profile=suite
            fi
            ;;
    esac
fi

case "$profile" in
    report)
        requirements=(-r "$locks/coverage-report-$tag.txt")
        ;;
    parity|suite)
        tools="$RUNNER_TEMP/$profile-tools.txt"
        flag=--tools
        if [[ $profile == suite ]]; then
            flag=--suite-tools
            python scripts/security/build_restricted_pillow_wheel.py
        fi
        python scripts/ci/parity.py "$flag" "$locks/ci-hf-$tag.txt" > "$tools"
        requirements=(-r "$locks/release-install-$tag.txt" -r "$tools")
        if [[ $profile == suite ]]; then
            requirements+=(--find-links runtime/wheels)
        fi
        ;;
    full)
        python scripts/security/build_hardened_accelerate_wheel.py bootstrap
        python scripts/security/build_restricted_pillow_wheel.py
        requirements=(--find-links runtime/wheels -r "$locks/ci-hf-$tag.txt")
        ;;
    *)
        echo "Unknown CI dependency profile: $profile" >&2
        exit 2
        ;;
esac

uv pip install --python "$(command -v python)" --compile-bytecode --require-hashes --no-config "${requirements[@]}"
