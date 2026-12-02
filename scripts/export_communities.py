"""Export the software -> community mapping used in the paper (run once, by the authors).

Recomputes the Louvain partition exactly as in article2swmath_prediction.ipynb
(edge list read as a DiGraph, converted to undirected, resolution=1.0,
random_state=42), checks it against the community sizes reported in the paper,
and writes data/software_communities.csv so that nobody has to rerun Louvain
to inspect a community.

Usage (from the repository root, with the Zenodo files downloaded):
    python scripts/export_communities.py \
        --edgelist processed_graph.edgelist \
        --metadata software_metadata.zip \
        --out data/software_communities.csv
"""
import argparse
import csv
import json
import os
import sys
import zipfile
from collections import Counter

import networkx as nx
import community.community_louvain as community_louvain

# Sizes of the ten largest communities as reported in the paper (Figure 1).
PAPER_TOP10_SIZES = {73: 7070, 13: 5194, 11: 4549, 33: 2771, 74: 2257,
                     6: 2210, 2: 2209, 21: 2194, 59: 915, 7: 729}
PAPER_N_COMMUNITIES = 197


def load_graph(path):
    """Same parsing as the notebook: commas -> spaces, DiGraph, int nodes."""
    with open(path) as f:
        lines = [line.replace(",", " ") for line in f]
    g = nx.parse_edgelist(lines, create_using=nx.DiGraph, nodetype=int)
    return g.to_undirected()


def as_list(value):
    """Flatten a metadata field that may be a string, a list, or a list of dicts."""
    if value is None:
        return []
    if isinstance(value, (str, int)):
        return [str(value)]
    out = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("code") or item.get("name") or item.get("id") or ""
        if str(item):
            out.append(str(item))
    return out


def load_metadata(zip_path):
    """Read one JSON record per software from software_metadata.zip."""
    records, skipped = {}, []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            if "__MACOSX" in name:
                continue
            try:
                rec = json.loads(zf.read(name))
            except json.JSONDecodeError:
                skipped.append(name)
                continue
            if isinstance(rec, dict) and isinstance(rec.get("result"), dict):
                rec = rec["result"]
            if not isinstance(rec, dict):
                skipped.append(name)
                continue
            if "name" not in rec and rec and all(isinstance(v, dict) for v in rec.values()):
                batch = list(rec.values())   # one file = many records keyed by ID
            else:
                batch = [rec]
            for r in batch:
                sid = r.get("id") or os.path.splitext(os.path.basename(name))[0]
                records[int(sid)] = r
    if skipped:
        print(f"Skipped {len(skipped)} unreadable metadata files, e.g. {skipped[:3]}")
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--edgelist", default="processed_graph.edgelist")
    ap.add_argument("--metadata", default="software_metadata.zip")
    ap.add_argument("--out", default="data/software_communities.csv")
    ap.add_argument("--force", action="store_true",
                    help="write the file even if sizes differ from the paper")
    args = ap.parse_args()

    g = load_graph(args.edgelist)
    print(f"Graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} undirected edges")
    partition = community_louvain.best_partition(g, resolution=1.0, random_state=42)
    sizes = Counter(partition.values())
    print(f"Louvain: {len(sizes)} communities, "
          f"Q = {community_louvain.modularity(partition, g):.4f}")

    # Louvain output depends on library versions: refuse to export a partition
    # that does not match the one described in the paper.
    mismatches = {c: (sizes.get(c), n) for c, n in PAPER_TOP10_SIZES.items()
                  if sizes.get(c) != n}
    if len(sizes) != PAPER_N_COMMUNITIES or mismatches:
        print(f"Partition differs from the paper: {len(sizes)} communities "
              f"(paper: {PAPER_N_COMMUNITIES}); size mismatches "
              f"{{community: (got, paper)}} = {mismatches}")
        if not args.force:
            sys.exit("Not writing the file. Check networkx/python-louvain versions, "
                     "or rerun with --force.")

    meta = load_metadata(args.metadata) if os.path.exists(args.metadata) else {}
    if not meta:
        print(f"No metadata found at {args.metadata}: writing IDs only.")
    print(f"Metadata found for {sum(s in meta for s in partition)} of {len(partition)} software")

    rows = []
    for sid, cid in partition.items():
        rec = meta.get(sid, {})
        msc_top = sorted({code[:2] for code in as_list(rec.get("classification"))})
        rows.append({
            "software_id": sid,
            "community_id": cid,
            "name": rec.get("name", ""),
            "articles_count": rec.get("articles_count", ""),
            "msc_top_level": ";".join(msc_top),
            "programming_languages": ";".join(as_list(rec.get("programming_languages"))),
            "zbmath_url": rec.get("zbmath_url", ""),
        })
    rows.sort(key=lambda r: (r["community_id"],
                             -int(r["articles_count"] or 0), r["software_id"]))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
