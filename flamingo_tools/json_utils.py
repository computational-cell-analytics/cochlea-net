import json
import os
from typing import Dict, List, Optional


def export_dictionary_as_json(
    param_dict: dict,
    output_path: str,
    force_overwrite: bool = False,
):
    """Export a dictionary as a file in JSON format.

    Args:
        param_dict: Parameter dictionary.
        out_path: Output path for JSON file.
        force_overwrite: Flag for forcefully overwriting file.
    """

    if force_overwrite or not os.path.isfile(output_path):
        with open(output_path, "w") as f:
            json.dump(param_dict, f, indent='\t', separators=(',', ': '))
    else:
        print(f"Skipping creation of {output_path}. Table already exists.")


def check_new_key(output_path: Optional[str], key: str, overwrite: bool = False):
    """Make sure that a new result does not replace an existing top-level key of a JSON file by accident.

    Call it before a long computation whose result goes into the file. A missing file or a
    missing output_path passes.

    Args:
        output_path: Path of the JSON file, or None if no file is written.
        key: Top-level key that the result will get.
        overwrite: Allow the replacement of an existing key.

    Raises:
        ValueError: If the file has the key and overwrite is False.
    """
    if overwrite or output_path is None or not os.path.isfile(output_path):
        return
    with open(output_path, "r") as f:
        existing = json.load(f)
    if key in existing:
        raise ValueError(f"{output_path} already has an entry '{key}'. Pass --overwrite to replace it.")


def update_json(
    param_dict: dict,
    output_path: str,
):
    """Merge a dictionary into a file in JSON format.

    Creates the file if it does not exist yet. Replaces the top-level keys of param_dict
    and keeps all other top-level keys of the existing file.

    Args:
        param_dict: Parameter dictionary.
        output_path: Output path for JSON file.
    """
    data = {}
    if os.path.isfile(output_path):
        with open(output_path, "r") as f:
            data = json.load(f)

    data.update(param_dict)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent='\t', separators=(',', ': '))
    print(f"Saved results to {output_path}")


# Keys of a shared processing parameter file that describe the cochlea itself. They are passed to
# every processing step.
COMMON_KEYS = frozenset({
    "dataset_name", "segmentation_channel", "cell_type", "image_channel", "component_list",
    "voxel_size",
})

# Keys that only one processing step consumes, per section of the file. The section names are the
# names of the console scripts. test/test_json_utils.py asserts that every key here is a parameter
# of the matching *_single function, so the table cannot drift away from the signatures.
STEP_KEYS: Dict[str, frozenset] = {
    "label_components": frozenset({
        "component_list_path", "max_edge_distance", "min_component_length", "min_size",
        "custom_dic", "max_path_deviation", "refine_row", "merge_components",
    }),
    "tonotopic_mapping": frozenset({
        "apex_position", "component_mapping", "include_gap", "animal", "otof", "path_method",
    }),
    "object_measures": frozenset({"use_bg_mask"}),
}

# A block extraction entry is recognised by its crop centers, which no processing file has.
FLAT_KEY = "crop_centers"

# A sectioned entry needs both to name its segmentation table; a flat one only needs the cochlea,
# because 25 of the 75 block extraction entries describe raw image crops and name no segmentation.
REQUIRED_KEYS = ("dataset_name", "segmentation_channel")
REQUIRED_KEYS_FLAT = ("dataset_name",)


def load_processing_params(json_file: str, step: str) -> List[dict]:
    """Read the parameters of one processing step from a shared processing parameter file.

    A file describes one cochlea and one segmentation. It holds the common keys at the top level
    and one section per processing step. An empty section means the step ran with its defaults.
    An absent section means the step was not run for this cochlea, and the entry is skipped. A
    file that has no entry for the step yields an empty list, so that a loop over a whole folder
    is not interrupted by a cochlea which skipped the step.

    An entry that holds crop centers is a block extraction entry, which is flat by design. It is
    passed through unvalidated, so that the files doc/analysis.md feeds to
    flamingo_tools.object_measures keep working. Every other entry is read as a sectioned one and
    validated, so a misspelled section name is reported rather than quietly ignored.

    Args:
        json_file: Shared parameter file, a block extraction file, or a list of either.
        step: Name of the processing step, a key of STEP_KEYS.

    Returns:
        One flat parameter dictionary per entry that applies to the step, empty if none does.

    Raises:
        ValueError: If the step is unknown, if a sectioned entry holds an unknown key, or if a
            required key is missing.
    """
    if step not in STEP_KEYS:
        raise ValueError(f"Unknown processing step {step!r}. Expected one of {sorted(STEP_KEYS)}.")

    with open(json_file, "r") as f:
        data = json.load(f)
    entries = data if isinstance(data, list) else [data]

    allowed_top = COMMON_KEYS | set(STEP_KEYS)
    params = []
    for index, entry in enumerate(entries):
        where = f"{json_file} entry {index}"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} is not a parameter dictionary.")

        if FLAT_KEY in entry:
            # A block extraction entry. Pass it through as it is.
            missing = [key for key in REQUIRED_KEYS_FLAT if key not in entry]
            if missing:
                raise ValueError(f"{where} is missing the required key(s) {missing}.")
            params.append(dict(entry))
            continue

        missing = [key for key in REQUIRED_KEYS if key not in entry]
        if missing:
            raise ValueError(f"{where} is missing the required key(s) {missing}.")

        unknown = sorted(set(entry) - allowed_top)
        if unknown:
            raise ValueError(
                f"{where} holds unknown top-level key(s) {unknown}. Expected the common keys "
                f"{sorted(COMMON_KEYS)} or a section named after a processing step "
                f"{sorted(STEP_KEYS)}."
            )
        if step not in entry:
            continue
        section = entry[step]
        if not isinstance(section, dict):
            raise ValueError(f"{where} has a {step!r} section that is not a dictionary.")
        unknown = sorted(set(section) - STEP_KEYS[step])
        if unknown:
            raise ValueError(
                f"{where} has unknown key(s) {unknown} in its {step!r} section. "
                f"Expected {sorted(STEP_KEYS[step])}."
            )

        flat = {key: value for key, value in entry.items() if key in COMMON_KEYS}
        flat.update(section)
        params.append(flat)

    return params


def archive_processing_params(entry: dict, archive: str) -> str:
    """Write the parameters of a processing run into a shared processing parameter file.

    The entry of the file with the same "dataset_name" and "segmentation_channel" gets the keys of
    `entry`, so a section in `entry` replaces the whole section of the file. The other keys and
    sections of the file stay. An entry for another segmentation is added, and the file becomes a list.

    Args:
        entry: The common keys of the run and the section of one processing step.
        archive: Parameter file, or a directory that receives the file `<dataset_name>_<CELL_TYPE>.json`.

    Returns:
        The path of the parameter file.
    """
    if not archive.endswith(".json"):
        os.makedirs(archive, exist_ok=True)
        archive = os.path.join(archive, f"{entry['dataset_name']}_{entry['cell_type'].upper()}.json")

    entries = []
    if os.path.isfile(archive):
        with open(archive, "r") as f:
            data = json.load(f)
        entries = data if isinstance(data, list) else [data]

    keys = ("dataset_name", "segmentation_channel")
    match = next((old for old in entries if all(old.get(key) == entry[key] for key in keys)), None)
    if match is None:
        entries.append(entry)
    else:
        match.update(entry)

    with open(archive, "w") as f:
        json.dump(entries[0] if len(entries) == 1 else entries, f, indent='\t', separators=(',', ': '))
        f.write("\n")
    print(f"Saved the parameters to {archive}.")
    return archive
