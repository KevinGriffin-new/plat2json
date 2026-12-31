"""Offline tests for eval/corpus/find_plans.py.

No network and no Exa key: HTTP is stubbed, and the CLI runs in a subprocess
with EXA_API_KEY removed from the environment.
"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import find_plans as fp  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "exa_search_response.json")
SCRIPT = os.path.join(HERE, "find_plans.py")


def load_fixture():
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def run_cli(args, env_extra=None):
    env = dict(os.environ)
    env.pop("EXA_API_KEY", None)
    env.update(env_extra or {})
    return subprocess.run([sys.executable, SCRIPT] + args, capture_output=True,
                          text=True, env=env, timeout=120)


# --- URL lists ------------------------------------------------------------- #

def test_read_txt_url_list(tmp_path):
    p = tmp_path / "urls.txt"
    p.write_text("# comment\n\nhttps://a.example/one.pdf\n"
                 "https://b.example/two.pdf\tLot plan\thttps://b.example/agenda\n"
                 "not a url\n")
    recs = fp.read_url_list(str(p))
    assert [r["url"] for r in recs] == ["https://a.example/one.pdf",
                                        "https://b.example/two.pdf"]
    assert recs[1]["title"] == "Lot plan"
    assert recs[1]["source_page"] == "https://b.example/agenda"


def test_read_csv_url_list(tmp_path):
    p = tmp_path / "urls.csv"
    p.write_text("url,municipality,source_page\n"
                 "https://www.vernon.ca/a.pdf,Vernon,https://www.vernon.ca/agenda\n")
    recs = fp.read_url_list(str(p))
    assert recs == [{"url": "https://www.vernon.ca/a.pdf", "municipality": "Vernon",
                     "source_page": "https://www.vernon.ca/agenda"}]
    p2 = tmp_path / "noheader.csv"
    p2.write_text("https://x.example/p.pdf,extra\n")
    assert fp.read_url_list(str(p2)) == [{"url": "https://x.example/p.pdf"}]


def test_read_queries_skips_comments():
    qs = fp.read_queries(fp.DEFAULT_QUERIES)
    assert len(qs) >= 3
    assert all(not q.startswith("#") for q in qs)


# --- Exa response parsing -------------------------------------------------- #

def test_parse_exa_fixture():
    pdfs, pages = fp.parse_exa_response(load_fixture(), "q1")
    urls = [r["url"] for r in pdfs]
    # three PDF results (two are the same FileStream link), plus two PDF
    # links from the agenda page's extras
    assert len(pdfs) == 5
    assert len(fp.dedupe(pdfs)) == 4
    assert len(pages) == 1
    assert pages[0]["url"] == "https://example-city.example/agenda/2025-04-15"
    first = pdfs[0]
    assert first["plan_number"] == "EPP12345"
    assert first["doc_date"] == "2025-03-04"
    assert first["exa_query"] == "q1"
    linked = [r for r in pdfs if r["source_page"]]
    assert {r["url"] for r in linked} == {
        "https://example-city.example/files/staff-report.pdf",
        "https://example-city.example/files/subdivision-plan-KAP98765.pdf"}
    mr = [r for r in pdfs if "mapleridge" in r["url"]][0]
    assert mr["municipality"] == "Maple Ridge"
    assert mr["doc_date"] == "2025-06-03"
    assert all(r["license"] == "unknown" and r["redistribute"] is False for r in pdfs)


def test_parse_exa_empty_or_bad():
    assert fp.parse_exa_response({}, "q") == ([], [])
    assert fp.parse_exa_response(None, "q") == ([], [])
    assert fp.parse_exa_response({"results": [{"title": "x"}]}, "q") == ([], [])


def test_exa_request_body_shape():
    body = fp.exa_request_body("plans", 10, ["escribemeetings.com"])
    assert body["query"] == "plans"
    assert body["numResults"] == 10
    assert body["includeDomains"] == ["escribemeetings.com"]
    assert "category" not in body


def test_exa_search_uses_header_and_hides_key(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"results": []}'

    def opener(req, timeout=None):
        seen["headers"] = dict(req.header_items())
        seen["body"] = json.loads(req.data.decode())
        return Resp()

    out = fp.exa_search("q", 5, "SECRET-KEY", opener=opener)
    assert out == {"results": []}
    assert seen["headers"].get("X-api-key") == "SECRET-KEY"
    assert seen["body"]["numResults"] == 5

    import urllib.error

    def bad(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    with pytest.raises(RuntimeError) as ei:
        fp.exa_search("q", 5, "SECRET-KEY", opener=bad)
    assert "SECRET-KEY" not in str(ei.value)
    assert "401" in str(ei.value)


# --- dedupe + schema ------------------------------------------------------- #

def test_dedupe_by_url_and_sha():
    a = fp.new_record("https://H.example/a.pdf#frag", title="A")
    b = fp.new_record("https://h.example/a.pdf", municipality="Vernon")
    c = fp.new_record("https://mirror.example/a-copy.pdf", sha256="ab" * 32)
    d = fp.new_record("https://other.example/a.pdf", sha256="ab" * 32, bytes=10)
    e = fp.new_record("https://other.example/b.pdf", sha256="cd" * 32)
    out = fp.dedupe([a, b, c, d, e])
    urls = sorted(r["url"] for r in out)
    assert urls == ["https://H.example/a.pdf#frag", "https://mirror.example/a-copy.pdf",
                    "https://other.example/b.pdf"]
    merged_url = [r for r in out if r["url"].startswith("https://H.example")][0]
    assert merged_url["municipality"] == "Vernon" and merged_url["title"] == "A"
    merged_sha = [r for r in out if r["url"].startswith("https://mirror")][0]
    assert merged_sha["aliases"] == ["https://other.example/a.pdf"]
    assert merged_sha["bytes"] == 10


def test_record_schema():
    r = fp.new_record("https://pub-coquitlam.escribemeetings.com/FileStream.ashx?DocumentId=5")
    for k in fp.RECORD_FIELDS:
        assert k in r
    assert r["license"] == "unknown"
    assert r["redistribute"] is False
    assert r["label_status"] == "unlabeled"
    assert r["municipality"] == "Coquitlam"
    assert r["host"] == "pub-coquitlam.escribemeetings.com"


def test_plan_number_and_date_guesses():
    assert fp.guess_plan_number("Proposed Plan EPP 54321 subdivision") == "EPP54321"
    assert fp.guess_plan_number("nothing here") is None
    assert fp.guess_date("Council - January 14, 2025") == "2025-01-14"
    assert fp.guess_date("3 March 2024 agenda") == "2024-03-03"
    assert fp.guess_date("file 2023-11-07 item") == "2023-11-07"


def test_extract_pdf_links():
    page = ('<a href="/docs/plan.pdf">Subdivision Plan</a>'
            '<a href="FileStream.ashx?DocumentId=77">Attachment</a>'
            '<a href="/about">About</a>')
    links = fp.extract_pdf_links(page, "https://pub-vernon.escribemeetings.com/Meeting.aspx?Id=1")
    assert links == [
        ("https://pub-vernon.escribemeetings.com/docs/plan.pdf", "Subdivision Plan"),
        ("https://pub-vernon.escribemeetings.com/FileStream.ashx?DocumentId=77", "Attachment"),
    ]


# --- split ----------------------------------------------------------------- #

def test_split_is_deterministic_and_near_fraction():
    recs = [fp.new_record(f"https://x.example/{i}.pdf") for i in range(2000)]
    first = [fp.assign_split(dict(r)) for r in recs]
    second = [fp.assign_split(dict(r)) for r in recs]
    assert first == second
    frac = first.count("heldout") / len(first)
    assert 0.26 < frac < 0.34
    assert set(first) == {"dev", "heldout"}


def test_split_uses_content_hash_when_present():
    a = fp.new_record("https://x.example/a.pdf", sha256="11" * 32)
    b = fp.new_record("https://y.example/b.pdf", sha256="11" * 32)
    fp.assign_split(a)
    fp.assign_split(b)
    assert a["split"] == b["split"]
    assert a["split_basis"] == "sha256"
    c = fp.new_record("https://x.example/a.pdf")
    fp.assign_split(c)
    assert c["split_basis"] == "url"


# --- offline CLI ----------------------------------------------------------- #

def test_cli_offline_without_key(tmp_path):
    urls = tmp_path / "urls.txt"
    urls.write_text("https://a.example/one.pdf\nhttps://a.example/one.pdf\n"
                    "https://b.example/two.pdf\n")
    out = tmp_path / "cands.json"
    r = run_cli(["--urls", str(urls), "--out", str(out)])
    assert r.returncode == 0, r.stderr
    assert "[offline]" in r.stdout
    doc = json.loads(out.read_text())
    assert doc["run"]["mode"] == "offline"
    assert doc["run"]["exa_requests"] == 0
    assert len(doc["candidates"]) == 2
    for c in doc["candidates"]:
        assert c["redistribute"] is False
        assert c["license"] == "unknown"
        assert c["split"] in ("dev", "heldout")


def test_cli_offline_flag_ignores_key(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network must not be used")

    monkeypatch.setattr(fp, "exa_search", boom)
    out = tmp_path / "c.json"
    rc = fp.main(["--offline", "--out", str(out)], env={"EXA_API_KEY": "x"})
    assert rc == 0
    assert json.loads(out.read_text())["run"]["mode"] == "offline"


def test_cli_no_inputs_no_key_succeeds(tmp_path):
    out = tmp_path / "empty.json"
    r = run_cli(["--out", str(out)])
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["candidates"] == []


def test_cli_reverifies_existing_candidates(tmp_path):
    src = tmp_path / "old.json"
    src.write_text(json.dumps({"candidates": [
        {"url": "https://a.example/one.pdf"},
        {"url": "https://A.example/one.pdf"},
    ]}))
    out = tmp_path / "new.json"
    r = run_cli(["--candidates", str(src), "--out", str(out), "--offline"])
    assert r.returncode == 0, r.stderr
    cands = json.loads(out.read_text())["candidates"]
    assert len(cands) == 1
    assert cands[0]["redistribute"] is False


def _tiny_pdf(path):
    fitz = pytest.importorskip("pymupdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.insert_text((50, 50), "PLAN OF SUBDIVISION - TEST")
    page.draw_line((50, 100), (550, 100))
    page.draw_line((50, 100), (50, 350))
    doc.save(str(path))
    doc.close()


def test_download_fills_hash_and_triage_from_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    url = "https://a.example/plan.pdf"
    (cache / fp.cache_name(url)).write_bytes(b"")  # empty -> ignored
    pdf = cache / fp.cache_name(url)
    _tiny_pdf(pdf)
    urls = tmp_path / "u.txt"
    urls.write_text(url + "\n")
    out = tmp_path / "c.json"
    r = run_cli(["--urls", str(urls), "--out", str(out), "--download", str(cache)])
    assert r.returncode == 0, r.stderr
    c = json.loads(out.read_text())["candidates"][0]
    assert c["sha256"] == fp.sha256_file(str(pdf))
    assert c["bytes"] == pdf.stat().st_size
    assert c["triage"]["pages"] == 1
    assert c["triage"]["page1_has_text"] is True
    assert c["split_basis"] == "sha256"

def test_kind_guess_from_titles():
    k = lambda t, u="https://x.example/f": fp.guess_kind({"title": t, "url": u})
    assert k("Attachment 1 - Preliminary Subdivision Plan.pdf") == "plan"
    assert k("Attachment C - Preliminary Subdivison Plan.pdf") == "plan"
    assert k("REVISED SUBDIVISION PLAN") == "plan"
    assert k("Subdivision Application Form") == "agenda_or_report"
    assert k("AGENDA") == "agenda_or_report"
    assert k("Report of the Chief Administrative Officer") == "agenda_or_report"
    assert k("Something else") == "unknown"


def test_download_priority_puts_plans_first():
    recs = [fp.new_record("https://x.example/a.pdf", title="AGENDA"),
            fp.new_record("https://x.example/b.pdf", title="Other"),
            fp.new_record("https://x.example/c.pdf", title="Proposed Subdivision Plan")]
    assert [r["url"][-5] for r in sorted(recs, key=fp.download_priority)] == ["c", "b", "a"]


def test_finalize_sets_kind_guess_and_keeps_license_flags():
    out = fp.finalize([{"url": "https://x.example/p.pdf", "title": "Subdivision Plan",
                        "redistribute": True}])
    assert out[0]["kind_guess"] == "plan"
    assert out[0]["redistribute"] is False
