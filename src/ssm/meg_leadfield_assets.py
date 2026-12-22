"""Local-only, provenance-aware MEG asset discovery and MNE adapters.

The optional MNE dependency is imported only after a candidate is found. File
names alone never establish a BEM forward model or empirical noise provenance.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import re

import numpy as np


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def array_hash(value):
    a = np.ascontiguousarray(value)
    value_hash = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    value_hash.update(a.tobytes())
    return value_hash.hexdigest()


def default_search_roots(workspace):
    home = Path.home()
    roots = [Path(workspace), Path(workspace).parent, home/"mne_data", home/".mne",
             home/".cache", home/"Documents", home/"Downloads", home/"OneDrive"]
    for key, value in os.environ.items():
        if key in ("SUBJECTS_DIR", "FREESURFER_HOME") or key.startswith("MNE_DATA"):
            roots.append(Path(value))
    config = home/".mne/mne-python.json"
    try:
        settings = json.loads(config.read_text()) if config.is_file() else {}
        roots.extend(Path(value) for key, value in settings.items()
                     if isinstance(value, str) and (key.startswith("MNE_DATA") or key == "SUBJECTS_DIR"))
    except (OSError, ValueError):
        pass  # Discovery records root access errors separately below.
    return list(dict.fromkeys(str(p.absolute()) for p in roots))


def asset_kind(path):
    name = path.name.lower()
    if re.search(r"[-_]fwd\.(fif(\.gz)?|h5)$", name):
        return "forward"
    if name.endswith(".json") and ("leadfield" in name or "forward" in name):
        return "provenance"
    if re.search(r"(leadfield|lead_field|gain|forward).*(\.mat|\.npz|\.npy|\.pkl)$", name):
        return "gain_matrix_candidate"
    if re.search(r"(cov|noise|empty.?room).*(\.fif(\.gz)?|\.npz|\.npy)$", name):
        return "noise_covariance"
    if name.endswith((".fif", ".fif.gz")):
        if "src" in name:
            return "source_space"
        if "bem" in name:
            return "head_model"
        if "trans" in name:
            return "coordinate_transform"
        return "sensor_geometry_candidate"
    if name.endswith(".annot"):
        return "cortical_atlas"
    if name in ("lh.white", "rh.white", "lh.pial", "rh.pial"):
        return "cortical_surface"
    return None


def discover(roots):
    rows, visited = [], set()
    skip = {".git", "__pycache__", "node_modules", ".venv-gpu", ".venv", "venv"}
    def error(exc):
        rows.append({"path": str(exc.filename), "kind": "search_error", "status": str(exc)})
    for root_text in roots:
        root = Path(root_text)
        try:
            stat = root.stat()
        except FileNotFoundError:
            rows.append({"path": str(root), "kind": "search_root", "status": "not_present"})
            continue
        except OSError as exc:
            error(exc)
            continue
        rows.append({"path": str(root), "kind": "search_root", "status": "searched"})
        paths = [(str(root.parent), [], [root.name])] if root.is_file() else os.walk(root, onerror=error, followlinks=False)
        for directory, dirs, files in paths:
            dirs[:] = sorted(d for d in dirs if d not in skip and not Path(directory, d).is_symlink())
            for name in sorted(files):
                path = Path(directory, name)
                key = str(path.absolute()).casefold()
                kind = asset_kind(path)
                if kind is None or key in visited:
                    continue
                visited.add(key)
                try:
                    stat = path.stat()
                    rows.append({"path": str(path.absolute()), "kind": kind, "status": "candidate_unvalidated",
                                 "size_bytes": stat.st_size, "sha256": file_hash(path)})
                except OSError as exc:
                    error(exc)
    rows.append({"path": "active_python:mne", "kind": "dependency",
                 "status": "installed" if importlib.util.find_spec("mne") else "not_installed"})
    return rows


def read_provenance(path):
    """Sidecar records actual forward method and underlying physical assets.

    Required fields: forward_method, dataset, real_meg_sensor_geometry,
    cortical_source_space, and physical_asset_paths. The latter are resolved
    relative to the sidecar and hashed; this is not inferred from a filename.
    """
    path = Path(path)
    p = json.loads(path.read_text(encoding="utf8"))
    if p.get("forward_method") not in ("BEM", "spherical"):
        raise ValueError("Forward provenance must identify BEM or spherical physics")
    if not p.get("real_meg_sensor_geometry") or not p.get("cortical_source_space") or not p.get("dataset"):
        raise ValueError("Real MEG sensor and cortical source provenance is required")
    if not p.get("physical_asset_paths"):
        raise ValueError("Physical forward-model assets must be identified")
    physical = []
    for item in p["physical_asset_paths"]:
        source = (path.parent/item).resolve()
        physical.append({"path": str(source), "sha256": file_hash(source)})
    p["physical_assets"] = physical
    p["provenance_path"] = str(path.resolve())
    p["provenance_sha256"] = file_hash(path)
    p["tier"] = 3 if p["forward_method"] == "spherical" else (2 if p.get("validated_sample_or_fsaverage") else 1)
    p["subject_specific"] = bool(p.get("subject_specific", False))
    return p


def _metadata_path(path):
    return Path(str(path)+".json")


def load_forward_asset(path, provenance_path=None):
    """Read a normal-oriented MNE forward or an explicitly documented export.

    NPZ schema: gain[sensor,dipole], sensor_positions[sensor,3] (meters),
    channel_names, channel_types, source_positions[dipole,3] (meters),
    hemispheres[dipole] ('lh'/'rh'), optionally anatomical patch_labels.
    NPZ provenance must additionally state fixed_cortical_normal_orientation.
    """
    path = Path(path)
    p = read_provenance(provenance_path or _metadata_path(path))
    if path.suffix.lower() == ".npz":
        if not p.get("fixed_cortical_normal_orientation"):
            raise ValueError("Exported gain must document fixed cortical normal orientation")
        with np.load(path, allow_pickle=False) as saved:
            fields = ("gain", "sensor_positions", "channel_names", "channel_types", "source_positions", "hemispheres")
            result = {key: saved[key].copy() for key in fields}
            result["patch_labels"] = saved["patch_labels"].copy() if "patch_labels" in saved else None
    else:
        import mne
        fwd = mne.read_forward_solution(path, verbose="ERROR")
        if any(s["type"] != "surf" for s in fwd["src"]) or len(fwd["src"]) != 2:
            raise ValueError("Two cortical surface source spaces are required")
        fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="ERROR")
        names = list(fwd["sol"]["row_names"])
        info = fwd["info"]
        channels = [info["ch_names"].index(name) for name in names]
        result = {"gain": np.asarray(fwd["sol"]["data"], float), "channel_names": np.asarray(names),
            "channel_types": np.asarray([mne.channel_type(info, k) for k in channels]),
            "sensor_positions": np.asarray([info["chs"][k]["loc"][:3] for k in channels]),
            "source_positions": np.asarray(fwd["source_rr"]),
            "hemispheres": np.concatenate([np.full(s["nuse"], side) for s, side in zip(fwd["src"], ("lh", "rh"))]),
            "patch_labels": None, "bad_channels": list(info.get("bads", []))}
        # Use existing low-rank cortical patch definitions when actually present.
        if p.get("patch_labels_path"):
            result["patch_labels"] = np.load(Path(p["provenance_path"]).parent/p["patch_labels_path"], allow_pickle=False)
    if not np.isfinite(result["gain"]).all() or not np.isfinite(result["source_positions"]).all():
        raise ValueError("Nonfinite physical forward")
    if len(set(result["channel_names"])) != len(result["channel_names"]):
        raise ValueError("Duplicate forward channel names")
    result.update(provenance=p, asset_path=str(path.resolve()), asset_sha256=file_hash(path))
    return result


def choose_asset(manifest, explicit_path=None, provenance_path=None):
    candidates = [explicit_path] if explicit_path else [r["path"] for r in manifest
        if r["kind"] in ("forward", "gain_matrix_candidate") and r["status"] == "candidate_unvalidated"]
    usable = []
    for path in candidates:
        try:
            asset = load_forward_asset(path, provenance_path if explicit_path else None)
            usable.append(asset)
            manifest.append({"path": str(path), "kind": "forward_validation", "status": "validated",
                "tier": asset["provenance"]["tier"], "sha256": asset["asset_sha256"]})
        except (OSError, ImportError, ValueError, KeyError, RuntimeError) as exc:
            manifest.append({"path": str(path), "kind": "forward_validation", "status": "rejected", "reason": str(exc)})
    return min(usable, key=lambda a: (a["provenance"]["tier"], a["asset_path"])) if usable else None


def construct_spherical_proxy(recipe_path, output):
    """Construct tier 3 only from real sensor Info, cortical src and transform.

    The explicit recipe supplies the physical sphere center/radius; synthetic
    sensor layouts or a generated random gain are never substituted.
    """
    import mne
    recipe_path = Path(recipe_path).resolve()
    recipe = json.loads(recipe_path.read_text())
    if not recipe.get("real_meg_sensor_geometry") or not recipe.get("cortical_source_space"):
        raise ValueError("Spherical proxy requires documented real sensors and cortical geometry")
    physical = {key:(recipe_path.parent/recipe[key]).resolve() for key in ("info_path","source_space_path","transform_path")}
    fingerprints = [{"path":str(p),"sha256":file_hash(p)} for p in physical.values()]
    center = np.asarray(recipe["sphere_center_m"],float)
    radius = float(recipe["sphere_radius_m"])
    if center.shape != (3,) or not np.isfinite(center).all() or not 0 < radius < 1:
        raise ValueError("Explicit physical sphere center and radius in meters are required")
    output = Path(output)
    output.mkdir(exist_ok=True)
    forward_path = output/"physics_based_spherical_head_proxy-fwd.fif"
    sidecar = _metadata_path(forward_path)
    recipe_digest = file_hash(recipe_path)
    if forward_path.exists():
        old = json.loads(sidecar.read_text())
        if old["recipe_sha256"] != recipe_digest or old["physical_assets_at_construction"] != fingerprints:
            raise ValueError("Frozen spherical proxy recipe or physical assets changed")
        return load_forward_asset(forward_path,sidecar)
    info = mne.io.read_info(physical["info_path"],verbose="ERROR")
    source = mne.read_source_spaces(physical["source_space_path"],verbose="ERROR")
    if len(source)!=2 or any(s["type"]!="surf" for s in source):
        raise ValueError("Proxy source space must contain left/right cortical surfaces")
    sphere = mne.make_sphere_model(r0=tuple(center),head_radius=radius,info=info,verbose="ERROR")
    fwd = mne.make_forward_solution(info,trans=physical["transform_path"],src=source,bem=sphere,
        meg=True,eeg=False,mindist=5.,n_jobs=1,verbose="ERROR")
    mne.write_forward_solution(forward_path,fwd,overwrite=False,verbose="ERROR")
    provenance = {"forward_method":"spherical","dataset":recipe["dataset"],"subject_specific":False,
        "real_meg_sensor_geometry":True,"cortical_source_space":True,"recipe_sha256":recipe_digest,
        "physical_asset_paths":[str(p) for p in physical.values()],"physical_assets_at_construction":fingerprints,
        "sphere_center_m":center.tolist(),"sphere_radius_m":radius,"mne_version":mne.__version__,
        "classification":"physics_based_spherical_head_proxy"}
    from src.utils.edge_uq_experiment_support import atomic_json
    atomic_json(provenance,sidecar)
    return load_forward_asset(forward_path,sidecar)


def load_noise(path, channels, forward_asset):
    """Require empirical-noise provenance tied to the exact physical forward."""
    path = Path(path)
    meta = json.loads(_metadata_path(path).read_text())
    if not meta.get("empirical_meg_noise") or meta.get("forward_sha256") != forward_asset["asset_sha256"]:
        raise ValueError("Noise must be genuine empirical MEG covariance for this forward system")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            names, matrix = list(saved["channel_names"]), saved["covariance"]
    else:
        import mne
        cov = mne.read_cov(path, verbose="ERROR")
        names, matrix = cov["names"], cov["data"]
        if np.ndim(matrix) == 1:
            matrix = np.diag(matrix)
    index = [names.index(name) for name in channels]
    return np.asarray(matrix)[np.ix_(index, index)], {"path": str(path), "sha256": file_hash(path),
            "provenance_sha256": file_hash(_metadata_path(path)), "status": "validated_empirical_same_system"}
