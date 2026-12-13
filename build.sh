#!/usr/bin/env bash
# Reproducible Dual-Mode Android APK build for Fields of Mistria (arm64-v8a):
#   Clean-Room Lazy JIT APK (default, zero copyrighted game files needed):
#     ./build.sh --lazy
#   Self-Build ARM64 AOT APK (with automatic Lazy-JIT fallback, from your own Linux PC copy):
#     ./build.sh --aot "/path/to/Fields of Mistria"
#     ./build.sh "/path/to/Fields of Mistria"
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
HOST_ROOT="${FOM_HOST_ROOT:-$ROOT}"
VERSION="${FOM_VERSION:-0.1.8}"
IMAGE="${FOM_BUILD_IMAGE:-fc2-build:1}"

MODE="lazy"
GAME_DIR=""
EXTRA_AOT_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --lazy)
            MODE="lazy"; shift ;;
        --aot)
            MODE="aot"; GAME_DIR="${2:-}"; shift 2 ;;
        --limit)
            EXTRA_AOT_ARGS+=("--limit" "${2:-}"); shift 2 ;;
        -h|--help)
            cat <<'EOF'
Usage:
  ./build.sh [--lazy]                                  Build Clean-Room Lazy JIT APK (no PC files needed)
  ./build.sh --aot "/path/to/Fields of Mistria"        Self-Build ARM64 AOT APK (with Lazy-JIT fallback)
  ./build.sh "/path/to/Fields of Mistria"              Shorthand for --aot
EOF
            exit 0 ;;
        *)
            if [[ -z "$GAME_DIR" && -d "$1" ]]; then
                MODE="aot"; GAME_DIR="$1"; shift
            else
                echo "Unknown argument: $1" >&2; exit 1
            fi ;;
    esac
done

if [ ! -f "$ROOT/third_party/SDL3-3.4.8/CMakeLists.txt" ]; then
    bash "$ROOT/tools/fetch_deps.sh"
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    IMAGE="fieldsofmistria-build:1"
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
        echo "==> Building Docker image $IMAGE (first run only)"
        docker build -t "$IMAGE" -f "$ROOT/docker/Dockerfile" "$ROOT"
    fi
fi

AOT_ASSETS_DIR="$ROOT/android/app/src/main/assets/aot"
cleanup_aot() { rm -rf "$AOT_ASSETS_DIR"; }
trap cleanup_aot EXIT
rm -rf "$AOT_ASSETS_DIR"

echo "==> [1/3] Building Clean-Room Cranelift ARM64 JIT (libfomjit.a)"
docker run --rm -v "$HOST_ROOT:/w" -w /w/jit "$IMAGE" \
    cargo build --release --target aarch64-linux-android --lib

if [[ "$MODE" == "aot" ]]; then
    if [[ -z "$GAME_DIR" || ! -d "$GAME_DIR" ]]; then
        echo "ERROR: Pass your local Fields of Mistria Linux PC directory (containing FieldsOfMistria & assets.zip)" >&2
        exit 1
    fi
    GAME_ABS="$(cd "$GAME_DIR" && pwd)"
    HOST_GAME="${FOM_HOST_GAME:-$GAME_ABS}"
    echo "==> [1b/3] Precompiling 3 ELF64 modules -> aarch64-linux-android AOT bundle..."
    mkdir -p "$AOT_ASSETS_DIR"
    docker run --rm -v "$HOST_ROOT:/w" -v "$HOST_GAME:/game:ro" -w /w/jit "$IMAGE" \
        bash -c '
            cargo build --release --bin aot_compile &&
            ./target/release/aot_compile /game /w/android/app/src/main/assets/aot --jobs "${JOBS:-$(nproc)}" "$@"
        ' -- "${EXTRA_AOT_ARGS[@]}"
fi

echo "==> [2/3] Cross-compiling libmain.so + libSDL3.so (arm64-v8a, ARMv8.0-A, 16-KiB aligned)"
docker run --rm -v "$HOST_ROOT:/w" -w /w "$IMAGE" bash /w/tools/build_android_so.sh

echo "==> [3/3] Assembling signed 16-KiB aligned Android APK (${MODE})"
python3 "$ROOT/tools/make_icon.py"
if [ -z "${FOM_KEYSTORE:-}" ]; then
    mkdir -p "$ROOT/work"
    if [ ! -f "$ROOT/work/release.keystore" ]; then
        docker run --rm -v "$HOST_ROOT:/w" "$IMAGE" \
            keytool -genkeypair -v -keystore /w/work/release.keystore -storepass android -keypass android \
            -alias fieldsofmistria -keyalg RSA -keysize 2048 -validity 10000 \
            -dname "CN=FieldsOfMistriaAndroid, O=LocalBuild" >/dev/null 2>&1
    fi
    FOM_KEYSTORE="/w/work/release.keystore"
    FOM_KEYSTORE_PASSWORD="android"
    FOM_KEY_ALIAS="fieldsofmistria"
    FOM_KEY_PASSWORD="android"
fi

docker run --rm -v "$HOST_ROOT:/w" -w /w/android \
    -e ANDROID_HOME=/sdk -e ANDROID_SDK_ROOT=/sdk \
    -e FOM_KEYSTORE="$FOM_KEYSTORE" \
    -e FOM_KEYSTORE_PASSWORD="${FOM_KEYSTORE_PASSWORD:-}" \
    -e FOM_KEY_ALIAS="${FOM_KEY_ALIAS:-}" \
    -e FOM_KEY_PASSWORD="${FOM_KEY_PASSWORD:-}" \
    "$IMAGE" \
    bash -c '
set -euo pipefail
echo "sdk.dir=/sdk" > local.properties
./gradlew assembleRelease --no-daemon
BT="$(ls -d /sdk/build-tools/* | sort -V | tail -n 1)"
"$BT/zipalign" -P 16 -f 4 app/build/outputs/apk/release/app-release.apk /tmp/fom-aligned.apk
"$BT/apksigner" sign --v2-signing-enabled true --v3-signing-enabled true --v4-signing-enabled false \
    --ks "$FOM_KEYSTORE" --ks-pass "pass:$FOM_KEYSTORE_PASSWORD" \
    --ks-key-alias "$FOM_KEY_ALIAS" --key-pass "pass:$FOM_KEY_PASSWORD" \
    --out app/build/outputs/apk/release/app-release.apk /tmp/fom-aligned.apk
"$BT/zipalign" -c -P 16 4 app/build/outputs/apk/release/app-release.apk
"$BT/apksigner" verify --verbose app/build/outputs/apk/release/app-release.apk | head -n 12
'

mkdir -p "$ROOT/out"
if [[ "$MODE" == "aot" ]]; then
    APK_NAME="FieldsOfMistria-Android-AOT-${VERSION}.apk"
else
    APK_NAME="FieldsOfMistria-Android-Lazy-${VERSION}.apk"
fi
cp "$ROOT/android/app/build/outputs/apk/release/app-release.apk" "$ROOT/out/${APK_NAME}"
(cd "$ROOT/out" && sha256sum "${APK_NAME}" > SHA256SUMS.txt)
ls -lh "$ROOT/out/${APK_NAME}"
cat "$ROOT/out/SHA256SUMS.txt"
