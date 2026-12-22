"""Read the paper's pooled domains and official PetFace test lists."""

import csv
from pathlib import Path
from types import SimpleNamespace


MANIFEST_GROUPS = {"wildlife71", "external9", "petface"}


def _rows(group, split_dir):
    if group == "petface":
        for file in sorted((split_dir / "petface").glob("*.txt")):
            with file.open(encoding="utf-8") as lines:
                for line in lines:
                    path = Path(line.strip())
                    if not path.parts:
                        continue
                    if path.parts[0] != file.stem or len(path.parts) != 3:
                        raise ValueError(f"Invalid PetFace path in {file}: {path}")
                    yield file.stem, int(path.parent.name), Path("PetFace/images") / path
    else:
        with (split_dir / f"{group}.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                # Some filenames have leading spaces. Do not strip CSV paths.
                yield row["domain"], int(row["local_id"]), Path(row["relative_path"])


def load_domains(name, root, split_dir, pid_begin=0):
    """Yield (qualified name, samples) for a group or one group:domain selector."""
    group, _, selected = name.partition(":")
    group = group.lower()
    domains = {}
    seen = set()
    root = Path(root)
    for domain, local_id, path in _rows(group, Path(split_dir)):
        if selected and domain.casefold() != selected.casefold():
            continue
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Expected a relative image path, got {path}")
        if path in seen:
            raise ValueError(f"Duplicate image in {group}: {path}")
        seen.add(path)
        domains.setdefault(domain, []).append((str(root / path), local_id))
    if not domains:
        raise ValueError(f"No images for {name!r} in {split_dir}")

    for domain, rows in domains.items():
        ids = sorted({local_id for _, local_id in rows})
        labels = {local_id: pid_begin + i for i, local_id in enumerate(ids)}
        samples = [(path, labels[local_id], 0, 0) for path, local_id in rows]
        pid_begin += len(labels)
        # The evaluator embeds the pool once and removes the self-match diagonal.
        yield f"{group}:{domain}", SimpleNamespace(train=samples, query=samples, gallery=samples)
