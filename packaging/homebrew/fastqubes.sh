#!/bin/bash
# The `fastqubes` command: puts the app that Homebrew brought into ~/Applications (Homebrew itself
# may not), the first time and after an upgrade, and opens it. With arguments it runs the engine
# itself (fastqubes --help).
set -euo pipefail
version=@VERSION@
archive=@ARCHIVE@
folder=${FASTQUBES_APPLICATIONS:-$HOME/Applications}
app=$folder/FastQubes.app
id=dev.amadrafi.fastqubes

of() { /usr/bin/plutil -extract "$1" raw "$app/Contents/Info.plist" 2>/dev/null || true; }

if [ -e "$app" ] && [ "$(of CFBundleIdentifier)" != "$id" ]; then
  echo "$app is not FastQubes: move it away and run fastqubes again." >&2
  exit 1
fi
if [ "$(of CFBundleShortVersionString)" != "$version" ]; then
  if /usr/bin/pgrep -qf "$app/Contents/MacOS/FastQubes"; then
    echo "FastQubes is open: quit it and run fastqubes again to update it to $version." >&2
    exit 1
  fi
  echo "Putting FastQubes $version into $folder ..."
  mkdir -p "$folder"
  new=$(mktemp -d "$folder/.fastqubes.XXXXXX") # beside it: then the last step is a rename
  trap 'rm -rf "$new"' EXIT
  /usr/bin/tar -xf "$archive" -C "$new" FastQubes.app
  rm -rf "$app"
  mv "$new/FastQubes.app" "$app"
fi
if [ $# -gt 0 ]; then
  rm -rf "${new:-}"
  export FASTQUBES_MODELS=$app/Contents/Resources/models
  exec "$app/Contents/Resources/engine/bin/python3" -I -B -m mlcube.web.main "$@"
fi
/usr/bin/open "$app"
