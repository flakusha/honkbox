@tool
extends EditorImportPlugin
## Honkbox engine-export bundle importer (fixture for
## TASK-godot-importer-fixture). Reads the bundle manifest (imported as
## `.honkbox.json`), validates the SHA-256 of every listed file, and
## instantiates the GLB scene. A malformed checksum fails the import with a
## named error — validation is never skipped or silently passed.

func _get_importer_name() -> String:
	return "honkbox.bundle"

func _get_visible_name() -> String:
	return "Honkbox Bundle"

func _get_recognized_extensions() -> PackedStringArray:
	return ["honkbox.json"]

func _get_resource_type() -> String:
	return "PackedScene"

func _get_save_extension() -> String:
	return "res"

func _get_priority() -> float:
	return 1.0

func _import(source_file: String, save_path: String, _options: Dictionary, _platform_variants: Array, _gen_files: Array) -> int:
	var text := FileAccess.get_file_as_string(source_file)
	if text.is_empty():
		printerr("honkbox-bundle: unreadable manifest: ", source_file)
		return ERR_FILE_CANT_READ
	var parsed := JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		printerr("honkbox-bundle: manifest is not a JSON object: ", source_file)
		return ERR_PARSE_ERROR
	var manifest: Dictionary = parsed
	if int(manifest.get("schema_version", 0)) != 1:
		printerr("honkbox-bundle: unsupported schema_version: ", manifest.get("schema_version", 0))
		return ERR_PARSE_ERROR
	var base := source_file.get_base_dir()
	var entries: Array = []
	var glb: Dictionary = manifest.get("glb", {})
	if glb.has("name"):
		entries.append(glb)
	for texture in manifest.get("textures", []):
		entries.append(texture)
	for splat in manifest.get("splats", []):
		entries.append(splat)
	for entry in entries:
		var entry_path: String = base.path_join(str(entry.get("name", "")))
		var expected: String = str(entry.get("sha256", ""))
		var actual := _sha256_file(entry_path)
		if actual.is_empty():
			printerr("honkbox-bundle: missing file: ", entry_path)
			return ERR_FILE_NOT_FOUND
		if actual != expected:
			printerr("honkbox-bundle: checksum mismatch: ", entry_path)
			return ERR_FILE_CORRUPT
	var glb_path: String = base.path_join(str(glb.get("name", "")))
	var scene := load(glb_path)
	if scene == null:
		printerr("honkbox-bundle: cannot instantiate glb: ", glb_path)
		return ERR_CANT_ACQUIRE_RESOURCE
	return ResourceSaver.save(scene, "%s.%s" % [save_path, _get_save_extension()])

## SHA-256 of a file, lowercase hex; empty when the file cannot be read.
func _sha256_file(path: String) -> String:
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		return ""
	var ctx := HashingContext.new()
	ctx.start(HashingContext.HASH_SHA256)
	while not file.eof_reached():
		ctx.update(file.get_buffer(65536))
	file.close()
	return ctx.finish().hex_encode()