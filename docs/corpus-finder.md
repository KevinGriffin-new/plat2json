# Corpus finder (optional Exa search)

`eval/corpus/find_plans.py` finds **candidate** public survey-plan and
subdivision-plan PDFs, mostly municipal council-agenda attachments, and records
where each one came from. The candidates can later be keyed by a person into
eval sets for plat2json.

It is a small eval helper. It is not a product, not a scraper service, and not
part of the extraction pipeline. The pipeline does not import it, and it adds
no dependency: it uses the Python standard library only. For triage it reuses
`vector_plan.looks_scanned` when PyMuPDF is installed, and otherwise falls back
to poppler (`pdfinfo` / `pdftotext`).

## Candidates are unlabeled

A candidate is only a URL plus provenance. It is **not** a golden and has no
ground truth. Every record carries `label_status: "unlabeled"` until someone keys
it into the repo's golden format. `kind_guess` (`plan`, `agenda_or_report`,
`unknown`) is a title/URL hint for sorting, not a label.

## Licensing: URL + hashes only

Municipal agenda PDFs carry no stated license. Public record is not the same
as public domain. So, following the redistribution rule in
`eval/README.md` and the Sweetwater-style entries:

- Downloaded PDFs stay in a local cache **outside git**. `.gitignore` already
  ignores `*.pdf` and `*.json`, and `eval/corpus/_cache/` is ignored as well.
- Records keep `url`, `sha256` and `bytes`, with `license: "unknown"` and
  `redistribute: false`, the same pattern as the `redistribute: false` entries in
  `eval/manifest.json`.
- Only numeric facts keyed later from a sheet may be committed.

## Held-out rule

Each record gets `split`: `dev` or `heldout`. The split is deterministic. It is
taken from the first 32 bits of `sha256("plat2json-corpus-v1:" + key)`, where the
key is the content `sha256` once the file is downloaded and the normalized URL
before that (`split_basis` says which). The default held-out fraction is 0.30
(`--heldout-frac`). Once a file is downloaded, re-running can move it between
splits, because the basis changes from URL to content hash. Freeze the split
once candidates are keyed.

**Held-out candidates, and anything keyed from them, are never used for
prompts, few-shot examples or tuning.** They are scored at most once per
variant. This matches the repo's frozen-set rules. The existing frozen sets
(Area Thirty3 / plat 482, the NCDOT sheets, Adams, `county_test`, the BLM/GLO
scans, the Sweetwater held-out plats) are not touched by this tool.

## Running it

### Without an Exa key (offline, the default)

With no `EXA_API_KEY` in the environment, or with `--offline`, the tool never
calls Exa and never fails because Exa is missing. It reads a hand-supplied URL
list and/or re-checks an existing candidates file: dedupe, license flags,
split.

```bash
# urls.txt: one URL per line ('#' comments allowed), optionally
#   URL<TAB>title<TAB>source_page
# urls.csv: header with a 'url' column, optional source_page, title,
#   municipality, doc_date, plan_number
python eval/corpus/find_plans.py --urls urls.txt --out /tmp/candidates.json
python eval/corpus/find_plans.py --candidates /tmp/candidates.json \
    --download /tmp/plat-corpus-cache --out /tmp/candidates.json --offline
```

### With an Exa key

```bash
export EXA_API_KEY=...        # never commit or print it
python eval/corpus/find_plans.py \
    --queries eval/corpus/queries_bc.txt \
    --max-queries 3 --max-results 10 \
    --follow-pages \
    --download /tmp/plat-corpus-cache --max-downloads 20 \
    --out /tmp/candidates_bc.json
```

- One `POST https://api.exa.ai/search` per query, with header `x-api-key` and
  body `{query, type: "auto", numResults, contents: {highlights: true}}`, plus
  `includeDomains` if `--include-domain` is given. This follows
  docs.exa.ai/reference/search.
- The current API has **no PDF file-type filter**, and `category` is legacy with
  no PDF category. So "PDF" goes in the query text, and results are filtered
  afterwards by URL shape (`.pdf`, eScribe `FileStream.ashx?DocumentId=`) or by
  content type on download.
- Credits are limited. `--max-queries` (default 3) and `--max-results`
  (default 10, max 100) cap the spend. The run metadata records the request
  count and Exa's `costDollars`.
- `--follow-pages` fetches each non-PDF Exa result, usually an agenda page,
  and collects its PDF links. The agenda page is kept as `source_page`. This
  costs no Exa credits, but one agenda page can link dozens of unrelated
  attachments.
- `--download DIR` saves PDFs to `DIR`, fills `sha256` and `bytes`, and adds
  `triage`: page count, `vector` vs `scanned` from `vector_plan.looks_scanned`,
  and whether page 1 has text. `--max-downloads N` caps the attempts, and
  plan-titled candidates are tried first. Failed downloads record
  `download_error`. Bot challenges (HTTP 403) and sign-in redirects are
  recorded, not bypassed.

## Output record

`url`, `source_page`, `title`, `municipality`, `host`, `doc_date`, `plan_number`,
`exa_query`, `discovered_by`, `retrieved_at`, `sha256`, `bytes`, `license`
(`"unknown"`), `redistribute` (`false`), `label_status` (`"unlabeled"`), `split`,
`split_basis`, `kind_guess`, `triage`, `download_error`, `aliases` (other URLs
that served the same file).

Duplicates are removed by normalized URL (fragments dropped, host lowercased,
eScribe `FileStream.ashx` paths compared case-insensitively) and then by
`sha256`.

## Tests

```bash
python -m pytest -q eval/corpus
```

The tests are offline: no network and no key. The Exa response fixture in
`eval/corpus/fixtures/` is synthetic.
