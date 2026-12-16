#!/bin/bash
# Builds Radionanny.app (a menu bar app) and installs it into /Applications.
# The app runs menubar.py via uv; requires: brew install ffmpeg uv
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-/Applications}"
APP="$DEST/Radionanny.app"
CONF="$HOME/Library/Application Support/Radionanny"

UV="$(command -v uv)" || { echo "uv is required: brew install uv"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required: brew install ffmpeg"; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$CONF"
cp "$HERE/nanny.py" "$HERE/menubar.py" "$APP/Contents/Resources/"

# settings with the camera URL go to Application Support (not inside the .app)
[ -f "$HERE/.env" ] && [ ! -f "$CONF/.env" ] && cp "$HERE/.env" "$CONF/.env"

cat > "$APP/Contents/MacOS/Radionanny" <<EOF
#!/bin/bash
# GUI apps get a minimal PATH; add Homebrew so ffmpeg/ffplay are found
export PATH="/opt/homebrew/bin:/usr/local/bin:\$PATH"
exec "$UV" run --quiet --script "\$(dirname "\$0")/../Resources/menubar.py" >> "\$HOME/Library/Logs/Radionanny.log" 2>&1
EOF
chmod +x "$APP/Contents/MacOS/Radionanny"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Radionanny</string>
  <key>CFBundleDisplayName</key><string>Radionanny</string>
  <key>CFBundleIdentifier</key><string>local.radionanny</string>
  <key>CFBundleExecutable</key><string>Radionanny</string>
  <key>CFBundleIconFile</key><string>icon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSUIElement</key><true/>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
</dict></plist>
EOF

# icon from the 👶 emoji (rendered with AppKit, no third-party tools)
ICONSET="$(mktemp -d)/icon.iconset"; mkdir -p "$ICONSET"
cat > "$ICONSET/../render.swift" <<'SWIFT'
import AppKit
let out = CommandLine.arguments[1]
for s in [16, 32, 64, 128, 256, 512, 1024] {
  let img = NSImage(size: NSSize(width: s, height: s)); img.lockFocus()
  let str = NSAttributedString(string: "👶", attributes: [.font: NSFont.systemFont(ofSize: CGFloat(s) * 0.8)])
  let sz = str.size(); str.draw(at: NSPoint(x: (CGFloat(s) - sz.width) / 2, y: (CGFloat(s) - sz.height) / 2))
  img.unlockFocus()
  let png = NSBitmapImageRep(data: img.tiffRepresentation!)!.representation(using: .png, properties: [:])!
  try! png.write(to: URL(fileURLWithPath: "\(out)/icon_\(s)x\(s).png"))
}
SWIFT
if swift "$ICONSET/../render.swift" "$ICONSET" 2>/dev/null; then
  for s in 16 32 128 256 512; do cp "$ICONSET/icon_$((s*2))x$((s*2)).png" "$ICONSET/icon_${s}x${s}@2x.png"; done
  rm -f "$ICONSET/icon_64x64.png" "$ICONSET/icon_1024x1024.png"
  iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/icon.icns" || echo "icon build failed (not critical)"
else
  echo "swift not available, building without an icon (not critical)"
fi

# warm up the uv environment so the first launch from Finder is fast
"$UV" sync --quiet --script "$APP/Contents/Resources/menubar.py" || true

echo "done: $APP"
echo "settings: $CONF/.env   log: ~/Library/Logs/Radionanny.log"
