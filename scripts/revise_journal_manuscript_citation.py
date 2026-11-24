"""Preserve manuscript v1 and bind a citation-only revision to existing evidence."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/research/journal-manuscript-revision-20261104"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    draft = ROOT / "docs/JOURNAL_MANUSCRIPT_DRAFT.md"
    prior_path = ROOT / "output/research/journal-manuscript-20261104/evidence-ledger.json"
    metadata_path = ROOT / "output/research/journal-fit-review-20261104/itt-crossref.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    original = draft.read_bytes()
    assert digest(original) == prior["draft_sha256"], "Original manuscript changed"
    for path, expected in prior["source_sha256"].items():
        assert digest((ROOT / path).read_bytes()) == expected, path
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))["message"]
    assert metadata["DOI"].lower() == "10.1109/itt69610.2025.11352938"
    assert metadata["page"] == "288-292"
    assert [(a["given"], a["family"]) for a in metadata["author"]] == [
        ("Omar", "Abuzaghleh"), ("Anas", "Arram"), ("Thaeer", "Kobbaey")]
    old = original.decode("utf-8")
    before = next(line for line in old.splitlines() if line.startswith("10. *A Comparative"))
    assert metadata["title"][0] in before
    after = before.replace("10. *", "10. Abuzaghleh, O., Arram, A., and Kobbaey, T. *", 1)
    after = after.replace("ITT 2025, DOI", "ITT 2025, pp. 288–292, DOI")
    after = after.replace("Bibliographic author metadata and full-text comparison remain pending", "Full-text comparison remains pending")
    old_link = "../output/research/journal-manuscript-20261104/evidence-ledger.json"
    new_link = "../output/research/journal-manuscript-revision-20261104/evidence-ledger.json"
    assert old.count(before) == old.count(old_link) == 1
    revised = old.replace(before, after).replace(old_link, new_link)
    assert revised.replace(after, before).replace(new_link, old_link) == old
    blocks = {}
    for name in ("BASELINE", "PRIMARY", "THRESHOLDS"):
        pattern = rf"<!-- BEGIN VERIFIED {name} -->.*?<!-- END VERIFIED {name} -->"
        block = re.search(pattern, old, re.S).group()
        assert block == re.search(pattern, revised, re.S).group()
        blocks[name] = digest(block.encode("utf-8"))
    # Refuse overwriting any previous revision or archive.
    OUT.mkdir(exist_ok=False)
    archive = OUT / "JOURNAL_MANUSCRIPT_DRAFT_v1.md"
    archive.write_bytes(original)
    ledger = dict(prior)
    ledger.update({
        "role": "Citation-only manuscript revision; unchanged scientific body and tables",
        "revision": 2,
        "draft_sha256": digest(revised.encode("utf-8")),
        "previous_draft_sha256": digest(original),
        "previous_draft_archive": str(archive.relative_to(ROOT)),
        "previous_ledger": str(prior_path.relative_to(ROOT)),
        "previous_ledger_sha256": digest(prior_path.read_bytes()),
        "citation_metadata_sha256": digest(metadata_path.read_bytes()),
        "revision_script_sha256": digest(Path(__file__).read_bytes()),
        "unchanged_table_block_sha256": blocks,
        "permitted_changes": ["Reference 10 authors/pages and pending-review note", "Appendix B evidence ledger link"],
        "limits": "Prior table evidence retained unchanged. ITT author metadata resolved; full-text comparison and author review remain pending.",
    })
    (OUT / "evidence-ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    draft.write_bytes(revised.encode("utf-8"))
    assert digest(archive.read_bytes()) == prior["draft_sha256"]
    print(json.dumps({"revision": 2, "unchanged_tables": list(blocks), "original_sources_verified": len(prior["source_sha256"]), "draft_sha256": ledger["draft_sha256"]}))


if __name__ == "__main__":
    main()
