#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: setup-model.sh MODEL_ARTIFACT_DIRECTORY Q36_RELEASE" >&2
    exit 2
fi

fail() {
    printf 'setup-model: %s\n' "$1" >&2
    exit 1
}

for directory do
    case "$directory" in
        /*) ;;
        *) fail "both directories must be absolute" ;;
    esac
done

cache=$1
release=$2
[ -d "$(dirname -- "$release")" ] || fail "the parent of Q36_RELEASE must exist: $release"
mkdir -p "$cache"
exec 9>>"$cache/.q36-model-download.lock"
/usr/bin/lockf 9

if [ -e "$release" ] || [ -L "$release" ]; then
    fail "release destination already exists: $release. Use make model-check for this installation or choose a new Q36_RELEASE."
fi

repository=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
manifest="$repository/release/q36-release-manifest.json"
manifest_value() {
    /usr/bin/plutil -extract "$1" raw -o - "$manifest"
}

revision=$(manifest_value language.artifact_revision)
base="https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/$revision"

fetch_artifact() {
    filename=$(manifest_value "$1.file")
    expected_size=$(manifest_value "$1.bytes")
    destination="$cache/$filename"
    partial="$destination.part"

    if [ -f "$destination" ]; then
        printf 'Using cached %s\n' "$filename"
        return
    fi
    [ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "expected a regular file at $destination"

    partial_size=0
    if [ -e "$partial" ] || [ -L "$partial" ]; then
        [ -f "$partial" ] && [ ! -L "$partial" ] || fail "expected a regular download file at $partial"
        partial_size=$(stat -f '%z' "$partial")
    fi
    if [ "$partial_size" -lt "$expected_size" ]; then
        curl --fail --location --retry 3 --continue-at - --output "$partial" "$base/$filename"
        partial_size=$(stat -f '%z' "$partial")
    fi
    [ "$partial_size" -eq "$expected_size" ] || fail "unexpected size for $partial: $partial_size bytes, expected $expected_size"
    mv "$partial" "$destination"
}

fetch_artifact language
fetch_artifact projector
sh "$repository/tools/build-static-release.sh" "$cache" "$release"
