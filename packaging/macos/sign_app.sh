#!/bin/bash
# Signs dist/FastQubes.app, which build_app.sh made, with the Developer ID certificate, has Apple
# notarize it, staples the ticket to it and packs it again. What it needs: packaging/macos/SIGNING.md.
#
#   NOTARY_KEY=AuthKey_X.p8 NOTARY_KEY_ID=X NOTARY_ISSUER_ID=... packaging/macos/sign_app.sh
#   packaging/macos/sign_app.sh --rehearse     # hardened runtime only: no certificate, no Apple
#
# The certificate is the "Developer ID Application" one in the keychain; SIGN_IDENTITY (its SHA-1)
# picks one of several.
set -euo pipefail
cd "$(dirname "$0")/../.."
app=$PWD/dist/FastQubes.app
engine=$app/Contents/Resources/engine
work=$PWD/build/sign
rm -rf "$work"
mkdir -p "$work"
cp packaging/macos/app.entitlements "$work/app.entitlements"

if [ "${1:-}" = --rehearse ]; then
  identity=-
  sign=(codesign --force --sign - --options runtime)
  # The hardened runtime loads only libraries of the same team, and without a certificate there is no
  # team. This is the one difference from the real thing.
  /usr/libexec/PlistBuddy -c "Add :com.apple.security.cs.disable-library-validation bool true" \
    "$work/app.entitlements"
else
  : "${NOTARY_KEY:?the .p8 file of the App Store Connect key}" "${NOTARY_KEY_ID:?}" "${NOTARY_ISSUER_ID:?}"
  identity=${SIGN_IDENTITY:-$(security find-identity -v -p codesigning |
    awk '/"Developer ID Application: / && !found { print $2; found = 1 }')}
  if [ -z "$identity" ]; then
    echo "No valid Developer ID Application certificate with its private key in the keychain" >&2
    exit 1
  fi
  sign=(codesign --force --sign "$identity" --options runtime --timestamp)
fi

# Apple's server for the timestamps does not always answer.
signed() {
  for wait in 5 20 0; do
    if "${sign[@]}" "$@"; then return; fi
    [ "$wait" = 0 ] || sleep "$wait"
  done
  return 1
}

echo "== Each program and library, from the inside out"
# Everything in Mach-O format, whatever its name: programs in one list, the rest in the other.
"$engine/bin/python3" -I -B - "$app/Contents/Resources" "$work" <<'PY'
import struct
import sys
from pathlib import Path

PROGRAM = 2  # MH_EXECUTE
programs, libraries = [], []
for path in sorted(Path(sys.argv[1]).rglob("*")):
    if path.is_symlink() or not path.is_file():
        continue
    with path.open("rb") as file:
        head = file.read(20)
        if head[:4] == b"\xca\xfe\xba\xbe" and 0 < int.from_bytes(head[4:8], "big") < 20:
            file.seek(int.from_bytes(head[16:20], "big"))  # several processors: the first one's
            head = file.read(20)
    if head[:4] == b"\xcf\xfa\xed\xfe":
        kind = struct.unpack("<I", head[12:16])[0]
        (programs if kind == PROGRAM else libraries).append(str(path))
for name, paths in ("programs", programs), ("libraries", libraries):
    Path(sys.argv[2], name).write_text("".join(f"{p}\n" for p in paths))
    print(len(paths), name)
PY
files=()
while IFS= read -r file; do files+=("$file"); done < "$work/libraries"
signed "${files[@]}" 2> "$work/libraries.log" || { cat "$work/libraries.log" >&2; exit 1; }
while IFS= read -r file; do
  # The engine opens the camera; the hardened runtime asks it for the entitlement, as well as the app.
  case $file in
    "$engine"/bin/python3*) signed --identifier dev.amadrafi.fastqubes.engine \
      --entitlements "$work/app.entitlements" "$file" ;;
    *) signed --identifier "dev.amadrafi.fastqubes.$(basename "$file")" "$file" ;;
  esac
done < "$work/programs"
signed --entitlements "$work/app.entitlements" "$app"
codesign --verify --deep --strict "$app"

echo "== Does the engine run with the hardened runtime?"
packaging/macos/check_engine.sh "$app"
codesign --verify --deep --strict "$app" # nothing was written into it

if [ "$identity" != - ]; then
  echo "== Notarized by Apple (minutes; the first ones of a new account can take much longer)"
  notary=(--key "$NOTARY_KEY" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER_ID")
  ditto -c -k --keepParent "$app" "$work/FastQubes.zip"
  # What counts is the status in the answer: notarytool can end well for an app Apple turned down.
  xcrun notarytool submit "$work/FastQubes.zip" "${notary[@]}" --wait --timeout 90m \
    --output-format json > "$work/submission.json" || true
  cat "$work/submission.json"
  id=$(plutil -extract id raw -o - "$work/submission.json")
  status=$(plutil -extract status raw -o - "$work/submission.json" || echo unknown)
  xcrun notarytool log "$id" "${notary[@]}" || true # warnings are only in here
  if [ "$status" != Accepted ]; then
    echo "Not notarized: $status (submission $id)" >&2
    exit 1
  fi
  rm "$work/FastQubes.zip"

  echo "== The ticket goes into the app"
  xcrun stapler staple "$app"
  xcrun stapler validate "$app"
  codesign --verify --deep --strict "$app"
  spctl --assess --type execute -vv "$app"
fi

packaging/macos/archive_app.sh
