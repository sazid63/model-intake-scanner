# Model intake review

- Model: `example/inert-model`
- Revision: `1234567890abcdef1234567890abcdef12345678`
- Disposition: **REVIEW_REQUIRED**
- Automatic approval: **No**
- Evidence: Local offline fixture (unverified; not a public observation).
- Inventory: 8 files; pinned tree and sibling list agree.

## Why this disposition

The inventory or exposed metadata contains signals that require review.

### Flagged paths

- `custom/weights.zzz`: Unclassified filename.
- `export/model.onnx`: Uninspected model format.
- `extra/bundle.zip`: Archive contents unknown.
- `pytorch_model-00001-of-00002.bin`: Possible unsafe-loader format.
- `src/modeling_demo.py`: Code or executable filename.

### Custom-code metadata hints

- `config.auto_map`

A safetensors filename does not validate the file or clear other findings.

## Next steps

- Keep these files out of the intake. Ask for a pinned release that does not require a legacy loader.
- Keep repository code untrusted. Route the file list to the owner of the code-review process.
- Leave archives unopened and ask for a file-level manifest from the publisher.
- Confirm which formats your intake policy allows. Treat unsupported formats as out of scope.
- Ask the publisher to identify the file and explain whether it is needed.
- Ask for a standard model or an explanation of its custom-code dependency. Do not enable remote code.
- Record the reviewer decision against this exact revision. Do not treat this report as approval.

## Limits

- This scanner does not fetch model artifacts, inspect bytes, verify signatures, deserialize files, or execute repository code.
- The Hub summary can omit custom-code metadata. JSON retains the full inventory and machine-readable disposition.
