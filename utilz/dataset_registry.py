"""Read organ-grouped dataset registries while supporting older flat files."""


def dataset_entries(groups):
    entries = {}
    for key, value in groups.items():
        if isinstance(value, dict) and all(isinstance(v, dict) for v in value.values()):
            rows = {name: {**entry, "organ": key} for name, entry in value.items()}
        else:
            rows = {key: value}
        for name, entry in rows.items():
            if name in entries:
                raise ValueError(f"Dataset {name!r} appears twice in the registry")
            entries[name] = entry
    return entries


def datasets_by_organ(entries):
    groups = {}
    for name, entry in entries.items():
        groups.setdefault(entry["organ"], {})[name] = {
            key: value for key, value in entry.items() if key != "organ"
        }
    return groups
