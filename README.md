# Model Intake Scanner

[![GitHub Actions](https://github.com/sazid63/model-intake-scanner/actions/workflows/test.yml/badge.svg)](https://github.com/sazid63/model-intake-scanner/actions/workflows/test.yml)

## Recruiter walkthrough

**Triage model artifacts without running their code.** Compare the pinned model directory with the provider’s inventory, identify risky or unknown artifact types, and send the decision to manual review.

- **Evidence:** 18 automated tests and three live Hugging Face revision inventories, covering 56 listed files. [Open the recorded results](results/public-hf-benchmark.json).
- **Reproduce:** `python benchmark.py --output results/local-retest.json`
- **Control tested:** A file extension or inventory is not a content-safety verdict. No model bytes, source files, or weights were downloaded.

```text
Pinned repository + revision → two metadata sources → inventory agreement → report and disposition
```

[View the cross-project proof matrix and run evidence](https://github.com/sazid63/chatbot-policy-lab/blob/main/PORTFOLIO.md).

**Related projects:** [chatbot-policy-lab](https://github.com/sazid63/chatbot-policy-lab) · [restricted-task-agent](https://github.com/sazid63/restricted-task-agent).

A read-only preflight gate for public Hugging Face **model repositories**, pinned to an exact commit. The scanner inventories filenames and labels possible unsafe loader formats, bundled code, archives, model formats it doesn't inspect, and unfamiliar files. It also looks for custom-code hints in the Hub's metadata summary. It cannot approve a repository.

## Run it

Requires Python 3.10+; no packages, tokens, or model runtimes.

```powershell
python intake.py openai-community/gpt2 607a30d783dfa663caf39e06633721c8d4cfcd7e
python intake.py example/inert-model 1234567890abcdef1234567890abcdef12345678 --fixture fixtures/mixed.json
python -m unittest discover -s tests -v
```

CLI JSON goes to stdout. Exit 1 means `REVIEW_REQUIRED`; exit 2 means `INCOMPLETE`. Exit 0 means only `NO_LISTED_FLAGS_MANUAL_REVIEW`, **not** pass/approved/trusted. All reports set `automatic_approval` to false. Local fixture provenance is explicitly unverified.


### Shareable Markdown review

```powershell
python intake.py example/inert-model 1234567890abcdef1234567890abcdef12345678 --fixture fixtures/mixed.json --format markdown
```

See the [generated offline example](results/offline-example.md). Markdown shows the disposition, key reasons, and concrete review steps; it keeps the same exit codes. External fields render as plain code spans with punctuation and control characters visibly escaped where needed. The report omits live timestamps and source URLs, and caps long fields and lists; the default JSON remains unchanged and retains the full evidence. Review real reports before sharing, especially filenames and local error details. The Markdown example is generated from an inert fixture, not the live benchmark.


## What the gate does

- Accepts a canonical `namespace/name` and a full lowercase 40-character commit SHA, not a branch, tag, alias, or arbitrary URL. Uses two HTTPS JSON endpoints on `huggingface.co`, never redirects, and does not consult ambient proxy settings or credentials.
- Confirms the pinned endpoint's model ID and SHA, requires public/ungated/enabled metadata, and compares the revision tree with the pinned metadata's sibling list. Fails closed for malformed responses, mismatched or empty inventories, limits, authentication failures, redirects, and pagination. It intentionally returns incomplete on paginated repositories instead of using a partial inventory.
- Classifies names, not executable content. `pytorch_model.bin` and recognized shards are flagged as possible unsafe-loader artifacts, not identified as verified pickle. A generic `.bin` is ambiguous. `.safetensors` is reported as an extension only, never proof that the file is valid, signed, or safe.
- Records nonempty `auto_map` and `custom_pipelines` keys in the Hub's exposed config/Transformers summary. The provider's summary may omit fields; marker absence does not mean that custom code is unnecessary. It does not parse a repository's raw config, card, source, assets, or archives.

This is intake triage, not content or runtime analysis. It does **not** inspect file signatures, dependency vulnerabilities, model backdoors, training data, hidden loader behavior, or the accuracy of upstream metadata. No repository files or weights are fetched, no pickle is deserialized, and no model code is executed. The sample is small and has no ground-truth labels; it measures inventory coverage and recorded dispositions, not recall or precision.

## Observed public inventory

Three deliberately chosen public models, inspected at the commits below from Windows. Both inventory sources agreed on the listed file count for each. Every repository exposes a `.safetensors` name **and** a possible unsafe-loader `pytorch_model.bin` name, so all three require review. The Hub summaries showed no listed custom-code markers; raw config was not inspected.

| Public model | Exact revision | Files | Possible unsafe loader | Other uninspected model formats | Unclassified |
| --- | --- | ---: | ---: | ---: | ---: |
| openai-community/gpt2 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | 26 | 1 | 9 | 0 |
| google-bert/bert-base-uncased | `86b5e0934494bd15c9632b12f734a8a67f723594` | 16 | 1 | 5 | 1 |
| BAAI/bge-small-en-v1.5 | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | 14 | 1 | 1 | 0 |

Full [benchmark JSON](results/public-hf-benchmark.json) contains exact endpoints and observation timestamps, classified filenames, CLI status codes, and observed wall times. Replicate against the same revisions with `python benchmark.py --output results/local-retest.json`. The benchmark creates a new file and never overwrites the observation. Offline tests do not make network requests; the GitHub Actions job uses read-only repository permissions and no saved checkout credentials.

Provider references: [Hub API specification](https://huggingface.co/.well-known/openapi.json), [Hugging Face's overview of pickle-related model security](https://huggingface.co/docs/hub/security-pickle), and [Transformers custom model documentation](https://huggingface.co/docs/transformers/custom_models).

Built with AI assistance. The committed fixtures and results document what was actually verified.
