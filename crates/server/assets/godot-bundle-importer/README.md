# Godot bundle-importer fixture (`TASK-godot-importer-fixture`)

Engine-owned `EditorImportPlugin` fixture: honkbox emits the bundle
manifest, the engine side imports it. honkbox ships no editor code — this
directory is a fixture the Rust tests parse, plus a sample bundle the
verifier re-hashes.

- `plugin.cfg` — Godot 4 plugin manifest (name, description, author,
  version, script entry).
- `honkbox_bundle_import.gd` — `@tool` script extending
  `EditorImportPlugin`: recognizes `.honkbox.json`, parses the manifest,
  SHA-256-checks every listed file (`HashingContext`), and instantiates the
  GLB scene. A malformed checksum fails the import (`ERR_FILE_CORRUPT`).
- `sample/` — one synthetic Godot-profile bundle: `manifest.json` (real
  SHA-256 rows), `albedo.bin` (placeholder map bytes), `scene.glb.b64`
  (base64 of the 48-byte minimal GLB — text-safe storage; the test decodes
  it and the decoded bytes hash to the manifest row).