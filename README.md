# Word-Level Bounding Boxes for `ai_extract` Entities

## Goal

Pinpoint *where inside a cited element* an `ai_extract` entity sits — the specific
**word(s)** of a paragraph or **cell** of a table — rather than the whole-element
citation bbox that `ai_extract` v2.1 returns.

## Background

`ai_parse_document` + `ai_extract` v2.1 (`enableCitations`) give **element-level**
citation bboxes (whole table / whole paragraph). To get a **word-level** bbox, crop
the cited element and use **OCR word boxes + string-matching** to find the entity —
OCR provides the *geometry*; a general VLM is the wrong tool for emitting pixel
coordinates.

## Contents

- **`notebooks/`** — the interactive POC notebooks with visualization.
- **`bundle/`** — the **productionized batch pipeline** (Databricks Asset Bundle):
  a 4-task job that parses, extracts, localizes, and exports one enriched JSON per
  document. This is what you run day-to-day.

## Pipeline shape

```mermaid
flowchart TD
    A["PDFs<br/>(UC Volume)"]
    B["Bronze<br/>parsed VARIANT + page images"]
    D["Extracted (flat)<br/>value + conf + element-level citation bbox"]
    E["Localized<br/>crop → Tesseract OCR → match → page coords"]
    F["Enriched JSON<br/>one file per document"]

    A -->|"ai_parse_document"| B
    B -->|"ai_extract 2.1 + enableCitations<br/>(whole document)"| D
    D -->|"crop + OCR localize"| E
    E -->|"export"| F
```

## Batch pipeline (`bundle/`)

A manually triggered, full-batch Databricks Asset Bundle. Every run reprocesses the
whole volume and overwrites its outputs (idempotent). The four tasks run in sequence
on serverless (env v5):

| # | Task (`bundle/src/`) | Writes |
|---|---|---|
| 01 | `01_bronze_parse.py` | `<prefix>_bronze_parsed_docs` (parsed VARIANT); page images to the artifact root |
| 02 | `02_extract_flat.py` | `<prefix>_extracted`, `<prefix>_extracted_flat` |
| 03 | `03_localize.py` | `<prefix>_ocr_tokens`, `<prefix>_localized`, `<prefix>_enriched` |
| 04 | `04_export_json.py` | one enriched JSON per document under the artifact root |

Config is driven by bundle variables — `catalog`, `schema`, `volume`, `volume_subdir`,
`table_prefix`, `export_json` — with defaults for the paystub dataset (default
`table_prefix` is `paystub_bbox_stream`). All generated artifacts live under:

```
/Volumes/<catalog>/<schema>/<volume>/_artifacts/<table_prefix>/
├── images/
├── crops/
└── enriched_json/<scope>/
```

where `<scope>` is the `volume_subdir` value (or `_root` when it is blank).

> **`reset_data` job parameter** (default `false`): when `true`, task 01 first drops
> all six pipeline tables and deletes the generated artifact subfolders before
> parsing. Source PDFs are never touched. Set it per-run with `--params
> reset_data=true` — no redeploy needed.

### Requirements

| Component | Requirement |
|---|---|
| `ai_parse_document` | DBR 17.1+ / serverless env v3+ |
| `ai_extract` 2.1 (citations + confidence) | DBR 18.2+ / serverless env v3+ (bundle pins env v5) |
| Tesseract OCR | pre-installed on DBR; task 03 `pip install`s `pytesseract rapidfuzz`. CPU-only |

### Runbook: upload → deploy → run → monitor → download

The source data lives in the **`fevm-azure`** workspace, volume
`fins_genai.unstructured_documents.paystubs`. Auth once (or when the token expires):

```bash
databricks auth login --profile fevm-azure
```

**1. Upload PDFs to the UC volume.** Copy your local PDFs (e.g. from `pdf_files/`)
into the volume — the parse reads it recursively, so root or any subfolder works:

```bash
databricks fs cp -r --overwrite ./pdf_files \
  dbfs:/Volumes/fins_genai/unstructured_documents/paystubs \
  --profile fevm-azure
```

**2. Deploy the bundle** (defaults process the whole volume; output scope is `_root`):

```bash
cd bundle
databricks bundle validate -t dev -p fevm-azure
databricks bundle deploy   -t dev -p fevm-azure
```

**3. Run the job.** Use `reset_data=true` for a clean rebuild:

```bash
databricks bundle run ai_extract_word_level_citation -t dev \
  --params reset_data=true -p fevm-azure
```

**4. Monitor progress.** `bundle run` blocks and prints a run URL plus state changes.
For task-level status while it runs, grab the run id from that URL (`.../run/<id>`):

```bash
databricks jobs get-run <run_id> -p fevm-azure \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['state']); [print(t['task_key'], t['state']) for t in d['tasks']]"
```

**5. Download the enriched JSON** from the volume to a local folder. With the
defaults the JSON is under `enriched_json/_root`:

```bash
databricks fs cp -r --overwrite \
  dbfs:/Volumes/fins_genai/unstructured_documents/paystubs/_artifacts/paystub_bbox_stream/enriched_json/_root \
  ./output_json \
  --profile fevm-azure
```

Each JSON has `image_name`, `path`, `image_uri`, the full `paystub_extracted`
response, and a `localizations` array carrying per-field `word_bbox` (word-level),
`element_bbox`, `best_bbox`, `match_score`, and `localized` flag.

### Where the JSON is saved

The JSON is written **back into the same UC volume as the PDFs** — not to a table and
not to your machine. Input PDFs and output JSON coexist in one volume:

```
/Volumes/fins_genai/unstructured_documents/paystubs/
├── <your PDFs>.pdf              ← input
└── _artifacts/
    └── paystub_bbox_stream/     ← <table_prefix>
        ├── images/              ← page images
        ├── crops/               ← element crops
        └── enriched_json/
            └── _root/           ← ★ output JSON (one file per document)
```

The exact output path is
`/Volumes/<catalog>/<schema>/<volume>/_artifacts/<table_prefix>/enriched_json/<scope>/`,
where `<scope>` is `_root` when `volume_subdir` is blank. `_root` is a literal folder
name, and `dbfs:/Volumes/...` (CLI) and `/Volumes/...` (notebook) are the same
location.

> **The `<scope>` folder is *not* your input PDF folder** — it is the `volume_subdir`
> value (`_root` when blank). Optionally, deploy with `--var volume_subdir=<name>` to
> make the pipeline read only `.../paystubs/<name>/` and write output to
> `.../enriched_json/<name>/`. If you also name your input subfolder `<name>`, the
> same name appears in two *different* places (input PDFs vs. output JSON), which is
> easy to confuse — leaving `volume_subdir` blank avoids this entirely.

### Run as one step (orchestration script)

For integrating this workflow as a **stage in a larger pipeline** (Airflow, a shell
pipeline, another service), `scripts/run_pipeline.py` wraps all four manual stages
into a single blocking, exit-code-returning call: **upload → deploy → run + wait →
download**. It exits non-zero if the job run fails, so an orchestrator can gate on it.

Its only dependency is the Databricks CLI on `PATH`. Authenticate with a named
profile (`--profile`) or the usual env vars (`DATABRICKS_HOST` / `DATABRICKS_TOKEN` /
`DATABRICKS_CONFIG_PROFILE`).

```bash
python scripts/run_pipeline.py \
  --pdf-dir ./pdf_files \
  --out-dir ./output_json \
  --profile fevm-azure
```

Or import it into a Python pipeline:

```python
from run_pipeline import run_batch

result = run_batch("./pdf_files", "./output_json", profile="fevm-azure")
# -> {"status": "success", "json_count": ..., "output_dir": "...", ...}
```

Each run is self-contained: the input subfolder (`--scope`, default `pipeline_input`)
is wiped and re-uploaded, and `reset_data=true` rebuilds all tables/artifacts, so only
the current batch is processed. This assumes runs are **strictly sequential** (the job
is `max_concurrent_runs: 1`). Key flags:

| Flag | Default | Purpose |
|---|---|---|
| `--pdf-dir` | _(required)_ | local folder of PDFs to process |
| `--out-dir` | _(required)_ | local folder to download enriched JSON into |
| `--scope` | `pipeline_input` | volume subfolder that isolates this batch |
| `--target` | `dev` | bundle target |
| `--profile` | _(env)_ | Databricks CLI profile |
| `--no-reset` | off | skip the `reset_data` cleanup |
| `--catalog` / `--schema` / `--volume` / `--table-prefix` | paystub defaults | override the UC location |

## POC notebooks (`notebooks/`)

| # | Notebook | Output |
|---|---|---|
| 01 | `01_parse_extract_citations.py` | `*_bronze_parsed_docs`, `*_extracted`, `*_extracted_flat` + inline `CitationRenderer` |
| 02 | `02_localize_and_visualize.py` | In-notebook localization + scored visualization (no table written) |

**NB01** parses the paystubs, runs one `ai_extract` over the whole parsed document (so
citations carry element bboxes), flattens to the renderer's shape, and ends with an
inline `CitationRenderer` (color-keyed per field, document dropdown) to eyeball the
element-level boxes. Inspection cells also confirm the citation shape: for
`ai_parse_document` VARIANT inputs, bbox citations carry ids and coordinates only, not
raw source-text snippets.

> Citation paths are **confirmed from a real run**: per-field ids at
> `$.response.<field>.citation_ids`, and the citation/page arrays at
> `$.metadata.citations` / `$.metadata.pages`.

**NB02** crops each cited element in-memory, runs Tesseract OCR, joins the citation
bbox back to parsed element text, fuzzy-matches the best candidate to token boxes
(union for multi-word), transforms crop-local coords back to page coords (additive
offset — OCR at the page image's own DPI, no scaling), draws the element box (blue)
plus accepted target box (red) or low-confidence best guess (amber dashed), and prints
a hit-rate.

**To run the POC:** attach `notebooks/01_parse_extract_citations.py` to DBR 18.2+ /
serverless env v3+ and run it top to bottom (it writes `config.yaml`), then run
`notebooks/02_localize_and_visualize.py`.
