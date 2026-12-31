# File: blender_addon/core/encoder/cbor_encode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""CBOR upload encoder.

Used by ``encode_obj`` (mesh.py) and ``encode_param`` (params.py).
Output wraps the producer dict in the schema-version envelope
``{version, kind, payload}`` defined by
``crates/ppf-cts-formats/src/envelope.rs`` and consumed by the Rust
server.

cbor2 is imported lazily so addon load doesn't fail on installs where
the wheel hasn't been pulled in yet (e.g. the test rig, which sideloads
the addon and bypasses the manifest's wheels list). Production users
get cbor2 via ``blender_manifest.toml``; the rig prepares it through
``debug/orchestrator.py``'s ``warmup_addon_install``.
"""

from __future__ import annotations

from tempfile import SpooledTemporaryFile
from itertools import islice

import numpy as np

SCHEMA_VERSION = 2
_MEMORY_LIMIT = 128_000_000


def _write_xyz_float_rows(encoder, value):
    """Write large capture xyz rows without Python-per-coordinate objects."""
    if (type(value) not in (np.ndarray, np.memmap) or value.ndim != 3
            or value.shape[-1] != 3 or value.dtype.kind != "f"
            or value.dtype.itemsize not in (4, 8) or not value.shape[1]
            or not hasattr(encoder, "write")):
        return False
    # This path is only used for the default noncanonical wire format.
    # Keep float encoder compatibility explicit, including the sign of zero.
    from ..module import get_cbor2
    if get_cbor2().dumps([0., -0., 1., -1.]) != bytes.fromhex(
            "84fb0000000000000000fb8000000000000000fb3ff0000000000000fbbff0000000000000"):
        return False
    encoder.encode_length(4, len(value))
    for frame in value:
        if not np.isfinite(frame).all():
            # cbor2 uses special encodings for infinities and NaN.
            encoder.encode(frame)
            continue
        encoder.encode_length(4, len(frame))
        wire_dtype = np.dtype([
            ("array", "u1"), ("float1", "u1"), ("x", ">f8"),
            ("float2", "u1"), ("y", ">f8"),
            ("float3", "u1"), ("z", ">f8"),
        ])
        for i in range(0, len(frame), 65536):
            block = frame[i:i + 65536]
            rec = np.empty(len(block), dtype=wire_dtype)
            rec["array"] = 0x83
            rec["float1"] = rec["float2"] = rec["float3"] = 0xfb
            rec["x"], rec["y"], rec["z"] = block.T
            encoder.write(rec.tobytes())
    return True


def _numpy_default(encoder, value):
    """cbor2 fallback for non-natively-encodable types.

    The producer dicts contain numpy arrays (vert / face / edge /
    transform) and numpy scalars (np.float32(...) for sim params).
    cbor2 doesn't know either, so we route through ``.tolist()`` /
    ``.item()`` to get plain Python types — which is also what the
    Rust serde schema decodes into (Vec<[f32; N]>, primitives).

    Tuples are already CBOR-encodable as arrays without help, so we
    don't override them here.
    """
    if isinstance(value, np.ndarray):
        # Preserve the original definite-length CBOR array and scalar encoding,
        # without materializing a whole captured animation as Python objects.
        # Each row goes through this same encoder; small leaves retain tolist's
        # exact dtype/scalar behavior. No samples, dimensions or proofs change.
        if value.ndim > 0 and value.nbytes > 1024 * 1024:
            if _write_xyz_float_rows(encoder, value):
                return
            encoder.encode_length(4, len(value))
            for row in value:
                encoder.encode(row)
        else:
            encoder.encode(value.tolist())
        return
    if isinstance(value, np.generic):
        encoder.encode(value.item())
        return
    raise TypeError(
        f"CBOR encoder cannot serialize {type(value).__name__} "
        f"(value: {value!r})"
    )


def dumps_envelope(kind: str, payload) -> bytes:
    """Wrap ``payload`` in the schema-version envelope and emit CBOR bytes.

    Args:
        kind: payload type tag, e.g. ``"Scene"`` or ``"Param"``. Must
            match the consumer's expected kind or it'll be rejected.
        payload: producer dict (data tree from ``_build_obj_data`` or
            ``_build_param_dict``). Numpy arrays and scalars inside
            are converted via ``_numpy_default``.

    Returns:
        CBOR-encoded bytes ready for ``upload_atomic``.
    """
    from ..module import get_cbor2

    cbor2 = get_cbor2()

    envelope = {"version": SCHEMA_VERSION, "kind": kind, "payload": payload}
    # The spool starts with BytesIO and only opens a disk file when the
    # encoded payload reaches the memory limit, with no estimation pass.
    with SpooledTemporaryFile(max_size=_MEMORY_LIMIT - 1, mode="w+b",
                              prefix="ppf-cbor-") as stream:
        cbor2.dump(envelope, stream, default=_numpy_default)
        size = stream.tell()
        stream.seek(0)
        data = stream.read()
        if len(data) != size:
            raise OSError("Incomplete staged CBOR read")
    return data


def _splittable_tree(root, minimum=8192):
    """Return container identities to split, or None for non-owned/RNA data.

    Preflight is deliberately synchronous: no value of an unverified tree is
    retained across a UI tick. Only plain Python values and owned NumPy memory
    may enter the yielding writer. Shared objects are visited once.
    """
    expanded = set()
    done = {}
    visiting = set()

    def inspect(value):
        kind = type(value)
        if value is None or kind in (bool, int, float, str, bytes):
            return False
        if isinstance(value, np.generic):
            if value.dtype.hasobject: raise TypeError('object scalar')
            return False
        if kind is np.ndarray:
            if value.dtype.hasobject: raise TypeError('object array')
            base = value
            while isinstance(base, np.ndarray) and base.base is not None:
                base = base.base
            if not (isinstance(base, np.ndarray) and base.base is None or isinstance(base, bytes)):
                raise TypeError('unowned array')
            return False
        if kind not in (dict, list, tuple):
            raise TypeError('non-plain value')
        identity = id(value)
        if identity in visiting: raise TypeError('cyclic container')
        if identity in done:
            return done[identity]
        visiting.add(identity)
        large = len(value) >= minimum
        # Pin maps commonly share one plain configuration for many integer
        # vertex indices. Validate that pattern without a Python call per key.
        if kind is dict and large:
            first = next(iter(value.values()))
            if (all(type(key) is int for key in value)
                    and all(item is first for item in value.values())):
                inspect(first)
                visiting.remove(identity)
                done[identity] = True
                expanded.add(identity)
                return True
        if kind is dict:
            for key, item in value.items():
                large = inspect(key) or large
                large = inspect(item) or large
        else:
            for item in value:
                large = inspect(item) or large
        visiting.remove(identity)
        done[identity] = large
        if large: expanded.add(identity)
        return large

    try:
        inspect(root)
    except (TypeError, RecursionError):
        return None
    return expanded


def _large_container_hint(payload, minimum=8192):
    """Bounded probe: small common payloads retain the original fast path."""
    if type(payload) is dict:
        pins = payload.get("pin_config")
        if type(pins) is dict:
            for mapping in pins.values():
                if type(mapping) is dict and len(mapping) >= minimum:
                    return True
    pending = [(payload, 0)]
    inspected = 0
    while pending and inspected < 64:
        value, depth = pending.pop()
        inspected += 1
        if type(value) not in (dict, list, tuple):
            continue
        if len(value) >= minimum:
            return True
        if depth >= 4:
            continue
        children = value.values() if type(value) is dict else value
        for index, child in enumerate(children):
            if index >= 8:
                break
            if type(child) in (dict, list, tuple):
                pending.append((child, depth + 1))
    return False


def dumps_envelope_steps(kind: str, payload):
    """Encode a proven plain-data tree in bounded groups on the UI thread."""
    if not _large_container_hint(payload):
        return dumps_envelope(kind, payload)
    expanded = _splittable_tree(payload)
    if not expanded:
        return dumps_envelope(kind, payload)
    from ..module import get_cbor2
    cbor2 = get_cbor2()
    with SpooledTemporaryFile(max_size=_MEMORY_LIMIT - 1, mode="w+b", prefix="ppf-cbor-") as stream:
        encoder = cbor2.CBOREncoder(stream, default=_numpy_default)

        def write_batch(batch, is_map):
            value = dict(batch) if is_map else batch
            raw = cbor2.dumps(value, default=_numpy_default)
            n = len(batch)
            header = 1 if n < 24 else 2 if n < 256 else 3 if n < 65536 else 5
            encoder.write(raw[header:])

        def write(value):
            value_type = type(value)
            if value_type is dict and id(value) in expanded:
                encoder.encode_length(5, len(value))
                first = next(iter(value.values()), None)
                if (len(value) >= 8192 and id(first) not in expanded
                        and all(type(key) is int for key in value)
                        and all(item is first for item in value.values())):
                    items = iter(value.items())
                    while True:
                        batch = list(islice(items, 1024))
                        if not batch:
                            break
                        write_batch(batch, True)
                        yield ("Encoding binary payload...", 0, 1)
                    return
                batch = []
                for key, item in value.items():
                    if id(key) in expanded or id(item) in expanded:
                        if batch:
                            write_batch(batch, True)
                            batch.clear()
                            yield ("Encoding binary payload...", 0, 1)
                        yield from write(key)
                        yield from write(item)
                    else:
                        batch.append((key, item))
                        if len(batch) == 1024:
                            write_batch(batch, True)
                            batch.clear()
                            yield ("Encoding binary payload...", 0, 1)
                if batch:
                    write_batch(batch, True)
                    yield ("Encoding binary payload...", 0, 1)
            elif value_type in (list, tuple) and id(value) in expanded:
                encoder.encode_length(4, len(value))
                batch = []
                for item in value:
                    if id(item) in expanded:
                        if batch:
                            write_batch(batch, False)
                            batch.clear()
                            yield ("Encoding binary payload...", 0, 1)
                        yield from write(item)
                    else:
                        batch.append(item)
                        if len(batch) == 1024:
                            write_batch(batch, False)
                            batch.clear()
                            yield ("Encoding binary payload...", 0, 1)
                if batch:
                    write_batch(batch, False)
                    yield ("Encoding binary payload...", 0, 1)
            else:
                encoder.encode(value)

        encoder.encode_length(5, 3)
        encoder.encode("version")
        encoder.encode(SCHEMA_VERSION)
        encoder.encode("kind")
        encoder.encode(kind)
        encoder.encode("payload")
        yield from write(payload)
        size = stream.tell()
        stream.seek(0)
        result = stream.read()
        if len(result) != size:
            raise OSError("Incomplete staged CBOR read")
        return result
