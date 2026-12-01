"""Read patent ZIPs in place; build a deterministic pilot corpus without extraction."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def read_record(archive, member):
    return json.loads(archive.read(member).decode("utf-8-sig"))["dataset"]


def build(source, output, split, per_category):
    archives = sorted(source.rglob("*.zip"))
    inventory = []
    for path in archives:
        with ZipFile(path) as archive:
            members = [i for i in archive.infolist() if i.filename.endswith(".json")]
            inventory.append({"archive": path.relative_to(source).as_posix(),
                              "json_entries": len(members),
                              "uncompressed_bytes": sum(i.file_size for i in members)})
    raw_archives = [p for p in archives if split in p.parts and "01.원천데이터" in p.parts]
    label_archives = [p for p in archives if split in p.parts and "02.라벨링데이터" in p.parts]
    if not raw_archives or not label_archives:
        raise ValueError(f"Missing raw/label archives for {split}")
    records = {}
    selected_entries = 0
    conflicting_ids = []
    for path in raw_archives:
        with ZipFile(path) as archive:
            members = sorted(n for n in archive.namelist() if n.endswith(".json"))
            if per_category:
                members = members[:per_category]
            for member in members:
                raw = read_record(archive, member)
                document_id = raw["documentId"]
                selected_entries += 1
                provenance = {"archive": path.relative_to(source).as_posix(), "member": member}
                if document_id in records:
                    if records[document_id]["raw"] != raw:
                        conflicting_ids.append(document_id)
                    records[document_id]["sources"].append(provenance)
                    continue
                records[document_id] = {"document_id": document_id, "raw": raw,
                                        "labels": [], "sources": [provenance]}
    for path in label_archives:
        with ZipFile(path) as archive:
            for member in sorted(n for n in archive.namelist() if n.endswith(".json")):
                # Filename is used only to avoid decoding labels outside the pilot.
                if Path(member).stem not in records:
                    continue
                label = read_record(archive, member)
                document_id = label["documentId"]
                if document_id in records and label not in records[document_id]["labels"]:
                    records[document_id]["labels"].append(label)
    if conflicting_ids:
        raise ValueError(f"Conflicting raw records for IDs: {conflicting_ids[:10]}")
    output.mkdir(parents=True, exist_ok=True)
    fields = ["document_id", "title", "abstract", "claims", "ipc", "categories",
              "keywords", "country_codes", "split", "quality_flags"]
    quality = Counter()
    categories = Counter()
    countries = Counter()
    missing_labels = []
    with (output / "patents.jsonl").open("w", encoding="utf-8") as jf, \
            (output / "patents.csv").open("w", encoding="utf-8-sig", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=fields)
        writer.writeheader()
        for document_id, record in sorted(records.items()):
            raw, labels = record["raw"], record["labels"]
            flags = []
            if not labels:
                missing_labels.append(document_id)
                flags.append("missing_label")
            for field in ("invention_title", "abstract", "claims"):
                if not raw.get(field, "").strip():
                    flags.append(f"missing_{field}")
            if len(raw.get("claims", "")) < 60:
                flags.append("short_claims_review")
            if len(raw.get("claims", "")) == 9999:
                flags.append("possible_claims_truncation")
            cats = sorted({l["Stext"] for l in labels})
            codes = sorted({l["country_code"] for l in labels})
            categories.update(cats)
            countries.update(codes)
            quality.update(flags)
            row = dict(zip(fields, [document_id, raw.get("invention_title", ""),
                raw.get("abstract", ""), raw.get("claims", ""), raw.get("ipc_all", ""),
                " | ".join(cats), " | ".join(sorted({l["keyword"] for l in labels})),
                " | ".join(codes), split, " | ".join(flags)]))
            writer.writerow(row)
            record.update(split=split, quality_flags=flags)
            jf.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"source": str(source.resolve()), "split": split,
              "selection": "lexicographic member order, first N JSONs per raw archive; 0 means all",
              "per_category": per_category, "raw_archives_selected": len(raw_archives),
              "selected_entries": selected_entries, "unique_documents": len(records),
              "missing_labels": missing_labels, "quality_flags": dict(quality),
              "categories": dict(categories), "countries": dict(countries),
              "inventory": inventory,
              "evaluation_note": "Classification labels are not search relevance judgments. No gold labels generated."}
    (output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("inventory", "categories")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("137.국가중점기술 분류 대응 특허데이터"))
    parser.add_argument("--output", type=Path, default=Path("data/patent_search_pilot"))
    parser.add_argument("--split", choices=["Training", "Validation"], default="Validation")
    parser.add_argument("--per-category", type=int, default=10)
    args = parser.parse_args()
    if args.per_category < 0:
        parser.error("--per-category must be nonnegative")
    build(args.source, args.output, args.split, args.per_category)
