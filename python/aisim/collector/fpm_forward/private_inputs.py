# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private worker delivery and redaction at retained diagnostic boundaries."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
from pathlib import Path

from aisim.fpm_contract import FPM_BENCHMARK_RESULT_GLOB, FPM_RESOLVED_CONFIG_GLOB

from .config import archive_generator_overrides, delivery_environment_value, resolve_archived_generator_overrides
from .runtime_instrumentation import OBSERVATION_SCHEMA

RECEIPT = ".private-delivery.json"
_OFFLINE_CONTROL_NAMES = {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}
_OFFLINE_CONTROL_VALUES = {
    "0": False,
    "1": True,
    "true": True,
    "false": False,
    "on": True,
    "off": False,
    "yes": True,
    "no": False,
}
# The CUDA Programming Guide caps the JIT cache at 4 GiB.
# https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-cache-maxsize
_CUDA_CACHE_LIMIT_BYTES = 4 * 1024**3


def private_values(overrides, *, verify=False, environment=None):
    """Keep the archived private names even when a newer collector recognizes a control as public."""
    archived = archive_generator_overrides(overrides)
    private = {item["name"] for item in archived["K8sConfig"]["extra_env"] if "value_from_env" in item}
    if verify:
        overrides = resolve_archived_generator_overrides(overrides, environment=environment)
    literals = {
        item["name"]: item["value"] for item in overrides.get("K8sConfig", {}).get("extra_env") or [] if "value" in item
    }
    return {
        name: value for name in private if (value := literals.get(name, delivery_environment_value(name))) is not None
    }


def _is_keyed_control(name, value):
    if name == "VLLM_USE_FASTOKENS":
        return value in {"0", "1"}
    if name in _OFFLINE_CONTROL_NAMES:
        return value.lower() in _OFFLINE_CONTROL_VALUES
    if name == "CUDA_CACHE_MAXSIZE":
        return re.fullmatch(r"[0-9]{1,10}", value) is not None and int(value) <= _CUDA_CACHE_LIMIT_BYTES
    return False


def _keyed_private_values(values):
    """Use name-scoped masking only for recognized controls with a valid value."""
    if not isinstance(values, dict):
        return {}
    return {name: value for name, value in values.items() if value and _is_keyed_control(name, value)}


def _matches_keyed_json_value(name, item, expected):
    if name in _OFFLINE_CONTROL_NAMES:
        if isinstance(item, str):
            return item.lower() == expected.lower()
        if isinstance(item, bool):
            return item is _OFFLINE_CONTROL_VALUES[expected.lower()]
    return item == expected or (type(item) in (bool, int, float) and str(item).lower() == expected.lower())


def diagnostic_text_values(values):
    """File reads and subprocess text capture normalize CRLF and bare CR to LF."""
    values = {value for value in values if value}
    return values | {value.replace("\r\n", "\n").replace("\r", "\n") for value in values if "\r" in value}


def diagnostic_value_forms(value):
    forms = {
        value,
        repr(value)[1:-1],
        json.dumps(value)[1:-1],
        json.dumps(value, ensure_ascii=False)[1:-1],
        shlex.quote(value),
    }
    if "'" in value:
        # Bash xtrace closes and reopens single quotes around an escaped quote.
        # Its outer quotes may surround a longer argument containing the value.
        escaped = value.replace("'", r"'\''")
        forms.update((escaped, "'" + escaped + "'"))
    return forms


def _ansi_c_interiors(value):
    if value.isascii() and value.isprintable() and "'" not in value and "\\" not in value:
        return ()
    # In ANSI-C quotes Bash uses octal UTF-8 bytes in the C locale, and
    # preserves printable multibyte characters in a UTF-8 locale.
    escapes = dict(
        zip(
            "\a\b\t\n\v\f\r\x1b\\'",
            (r"\a", r"\b", r"\t", r"\n", r"\v", r"\f", r"\r", r"\E", r"\\", r"\'"),
            strict=True,
        )
    )
    octal = []
    unicode_text = []
    for char in value:
        encoded = escapes.get(char)
        if encoded is None:
            encoded = (
                char
                if char.isascii() and char.isprintable()
                else "".join(f"\\{byte:03o}" for byte in char.encode("utf-8", errors="surrogatepass"))
            )
        octal.append(encoded)
        unicode_text.append(char if not char.isascii() and char.isprintable() else encoded)
    return {"".join(octal), "".join(unicode_text)}


def _literal_redactions(text, forms, offset=0):
    for form in forms:
        for match in re.finditer(re.escape(form), text):
            yield offset + match.start(), offset + match.end(), "<redacted>"


def _apply_redactions(text, redactions):
    chunks = []
    cursor = 0
    for start, end, replacement in sorted(redactions, key=lambda edit: (edit[0], -edit[1])):
        if start >= cursor:
            chunks.extend((text[cursor:start], replacement))
        cursor = max(cursor, end)
    chunks.append(text[cursor:])
    return "".join(chunks)


def _ansi_c_redactions(text, values):
    if "$'" not in text:
        return
    forms = {form for value in values if value for form in _ansi_c_interiors(value)}
    if forms:
        for match in re.finditer(r"\$'((?:\\.|[^'\\])*)('|\Z)", text, flags=re.DOTALL):
            if match[1] in forms:
                yield match.start(), match.end(), "<redacted>"
            else:
                yield from _literal_redactions(match[1], forms, offset=match.start(1))


def redact_ansi_c_words(text, values):
    """Preserve the ANSI-C masking interface used by runtime-probe diagnostics."""
    return _apply_redactions(text, _ansi_c_redactions(text, values))


def _literal_alternatives(forms):
    return "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))


def _keyed_redactions(text, name, value, *, json_value_quotes):
    # Shell assignments, environment maps and flat {name, value} log entries.
    key = re.escape(name)
    # A JSON object inside a logged message can escape the field quotes.
    field_quote = r"""(?:\\?["'])?"""
    env_key = rf"(?<!\w){field_quote}{key}{field_quote}\s*[:=]\s*"
    name_field = rf"(?<!\w){field_quote}name{field_quote}\s*:\s*{field_quote}{key}{field_quote}(?!\w)"
    value_field = rf"(?<!\w){field_quote}value{field_quote}\s*:\s*"
    field_separator = r"(?:\s*,\s*|[ \t]*\n[ \t]+)"
    # Validated controls are ASCII tokens. Retained shell commands may quote them.
    forms = {value, value.lower()}
    delimiter = r"[\s,;}\])|&<>]"
    color_escape = r"(?:\x1b|\\u001[bB])\[[0-9;:]*m"
    # Shell commands embedded in JSON can end with multiple closing quotes.
    closing = rf"""(?:\\?["']|{color_escape})*"""
    # Match sentence punctuation without treating a decimal point as a delimiter.
    sentence_end = rf"[.!?:]+(?={closing}(?:$|{delimiter}|\\[nrt]))"
    end = rf"(?={closing}(?:$|{delimiter}|\\[nrt]|{sentence_end}))"
    # A truncated record can end after the complete value but before its closing quote.
    line_end = r"(?=[\r\n]|\Z)"
    literal = _literal_alternatives(forms | {f"$'{form}'" for form in forms})
    truncated = _literal_alternatives(f"$'{form}" for form in forms)
    literal = rf"{literal}|(?:{truncated}){line_end}"
    token = rf"""(?P<quote>\\?["']|)(?P<token>{literal})(?:(?P=quote){end}|{line_end})"""
    patterns = (
        rf"(?P<prefix>{env_key}|{name_field}{field_separator}{value_field}){token}",
        rf"(?P<prefix>{value_field}){token}(?={field_separator}{name_field})",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            replacement = "<redacted>"
            if not match["quote"] and (match_quote := re.search(r'(\\?")\s*:\s*$', match["prefix"])):
                # Match the key's escaping when replacing an unquoted JSON scalar with a string.
                quote = match_quote[1]
                if quote in json_value_quotes:
                    replacement = f"{quote}<redacted>{quote}"
            yield match.start("token"), match.end("token"), replacement
    # Bash xtrace can quote the entire assignment as one argument.
    assignment = _literal_alternatives(forms)
    pattern = rf"""(?<!\w)\$?(?P<quote>["']){key}=(?P<token>{assignment})(?:(?P=quote){end}|{line_end})"""
    for match in re.finditer(pattern, text):
        yield match.start("token"), match.end("token"), "<redacted>"


_JSON_FIELD = re.compile(r'\s*"((?:[^"\\]|\\.)*)"\s*:\s*')
_JSON_FIELD_END = re.compile(r"\s*([,}])")
_JSON_RECORD_END = re.compile(r"[ \t]*(?:[\r\n]|\Z)")
_ESCAPED_JSON_OBJECT = re.compile(r'\{(?=(?:[ \t]|\\[nrt])*\\")(?:[^"\\\x00-\x1f]|\\(?:u[0-9a-fA-F]{4}|["\\/bfnrt]))*')
# A UTF-16 surrogate pair in a JSON string decodes to one Python character.
_JSON_STRING_CHARACTER = re.compile(
    r"\\u[dD][89aAbB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.|[^\\]"
)


def _json_env_fields(text, position, decoder):
    fields = {}
    while match := _JSON_FIELD.match(text, position):
        start = match.end()
        try:
            item, stop = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            return fields
        separator = _JSON_FIELD_END.match(text, stop)
        if not separator and not _JSON_RECORD_END.match(text, stop):
            # raw_decode can stop after a numeric prefix of an incomplete value.
            return fields
        if match[1] in {"name", "value"}:
            fields[match[1]] = item, start, stop
        if not separator or separator[1] == "}":
            return fields
        position = separator.end()
    return fields


def _json_env_redactions(text, keyed_values, *, quote_scalars, cut_escape=False):
    """Match name and value fields within one JSON object, preserving the log text."""
    if not keyed_values or '"name"' not in text or '"value"' not in text:
        return
    decoder = json.JSONDecoder()
    for opening in re.finditer(r'\{\s*(?=")', text):
        fields = _json_env_fields(text, opening.end(), decoder)
        if fields.keys() != {"name", "value"}:
            continue
        name = fields["name"][0]
        expected = keyed_values.get(name) if isinstance(name, str) else None
        item, start, stop = fields["value"]
        if expected is None or not _matches_keyed_json_value(name, item, expected):
            continue
        # An incomplete escape can extend a number but not a Boolean literal.
        if cut_escape and stop == len(text) and type(item) in (int, float):
            continue
        if isinstance(item, str):
            yield start + 1, stop - 1, "<redacted>"
        else:
            yield start, stop, '"<redacted>"' if quote_scalars else "<redacted>"


def _escaped_json_env_redactions(text, keyed_values, *, quote_scalars):
    if not keyed_values or r"\"name\"" not in text or r"\"value\"" not in text:
        return
    for match in _ESCAPED_JSON_OBJECT.finditer(text):
        escaped = match[0]
        try:
            decoded = json.loads(f'"{escaped}"')
        except ValueError:
            continue
        redactions = list(
            _json_env_redactions(
                decoded, keyed_values, quote_scalars=quote_scalars, cut_escape=text.startswith("\\", match.end())
            )
        )
        if redactions:
            # Keep the surrounding log text and its original escape sequences.
            offsets = [char.start() for char in _JSON_STRING_CHARACTER.finditer(escaped)] + [len(escaped)]
            offset = match.start()
            for start, stop, replacement in redactions:
                yield offset + offsets[start], offset + offsets[stop], json.dumps(replacement)[1:-1]


def redact(text, values):
    keyed_values = _keyed_private_values(values)
    if isinstance(values, dict):
        values = [value for name, value in values.items() if name not in keyed_values]
    values = diagnostic_text_values(values)
    forms = {form for value in values for form in diagnostic_value_forms(value)}
    # Do not insert a quote that can recreate a private value at a replacement boundary.
    json_value_quotes = {quote for quote in ('"', r"\"") if not any(char in form for char in quote for form in forms)}
    redactions = [
        edit
        for name, value in keyed_values.items()
        if name in text
        for edit in _keyed_redactions(text, name, value, json_value_quotes=json_value_quotes)
    ]
    redactions.extend(_json_env_redactions(text, keyed_values, quote_scalars='"' in json_value_quotes))
    redactions.extend(_escaped_json_env_redactions(text, keyed_values, quote_scalars=r"\"" in json_value_quotes))
    # Match both classes against the original text so neither can hide the other's match.
    redactions.extend(_ansi_c_redactions(text, values))
    redactions.extend(_literal_redactions(text, forms))
    return _apply_redactions(text, redactions)


def is_native_result(path: Path) -> bool:
    """Recognize collector-owned measurement, sidecar and identity filenames."""
    return (
        path.name in {"collector-provenance.json", "point_manifest_receipt.json", ".execution-run.json"}
        or ("config" not in path.name and path.match(FPM_BENCHMARK_RESULT_GLOB))
        or path.name.endswith((".repetitions.jsonl", ".token-streams.jsonl"))
        or any(
            path.match(pattern) for pattern in ("fpm-cpu-*.json", "fpm-memory-*.json", "fpm-execution-worker-*.json")
        )
    )


def _bound_observation(payload, phase_dir):
    if not isinstance(payload, dict) or payload.get("schema_version") != OBSERVATION_SCHEMA:
        return False
    if not isinstance(payload.get("instrumentation_binding"), dict) or payload.get("kind") not in {
        "worker",
        "scheduler",
    }:
        return False
    from .runtime_instrumentation import load_instrumentation, read_json
    from .runtime_observations import _validate_import_binding
    from .runtime_probe import CONTEXT_FILENAME

    # The phase directory contains collector-owned launch inputs. Worker JSON
    # can describe a binding but cannot choose the trusted manifest or launch.
    try:
        context = read_json(phase_dir / CONTEXT_FILENAME)
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", context["attempt_id"]):
            return False
        if any(
            payload.get(key) != context[key]
            for key in ("attempt_id", "phase", "configuration", "bundle_sha256", "launch")
        ) or any(payload.get(key) != context[key] for key in ("cell_id", "collector_attempt_id") if key in context):
            return False
        folder = (
            phase_dir.parent.parent / "runtime-observations" / context["attempt_id"]
            if "collector_attempt_id" in context
            else phase_dir.parent
        )
        bundle = load_instrumentation(folder / "instrumentation" / "manifest.json")
        if context["bundle_sha256"] != bundle.sha256:
            return False
        _validate_import_binding(payload, context["instrumentation_binding"], bundle)
    except (KeyError, OSError, TypeError, ValueError):
        return False
    return True


def _sanitize_observation(path, payload, values, update):
    """Only project diagnostic fields; preserve measured values and identity hashes."""
    changed = False

    def scrub(fields):
        nonlocal changed
        if isinstance(fields, list):
            for value in fields:
                scrub(value)
        if not isinstance(fields, dict):
            return
        for key, value in fields.items():
            if key in {"error", "capture_error"} and isinstance(value, str):
                clean = redact(value, values) if values is not None else "<redacted>"
                if clean != value:
                    fields[key] = clean
                    changed = True
            elif key != "launch":
                scrub(value)

    loaded = payload.get("loaded_model_config")
    if isinstance(loaded, dict) and isinstance(loaded.get("path"), str):
        old = loaded["path"]
        clean = redact(old, values) if values is not None else "<redacted>"
        if clean != old:
            loaded["path"] = clean
            changed = True
    scrub(payload)
    if changed:
        content = (json.dumps(payload, ensure_ascii=False) + "\n").encode()
        if update is None:
            path.write_bytes(content)
        else:
            update(path, content)


def redact_diagnostics(directory, values, *, cell=None, update=None, phase_dir=None):
    """Sanitize retained text after exact transport verification, before archival."""
    if not values:
        return
    keyed_values = _keyed_private_values(values)
    for name in ("raw", "logs"):
        root = Path(directory) / name
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                # Native measurements and source-bound observation envelopes are
                # structured evidence, not diagnostic config dumps. Replacing a
                # short environment value in their numeric JSON would corrupt it.
                if name == "raw" and is_native_result(path):
                    continue
                try:
                    original = path.read_text()
                except UnicodeDecodeError:
                    if update is None:
                        path.unlink()
                    else:
                        update(path, None)
                    continue
                sanitized = redact(original, values)
                if path.suffix == ".json":
                    try:
                        payload = json.loads(original)
                    except ValueError:
                        pass  # Preserve malformed diagnostic text, with secrets removed.
                    else:
                        if name == "raw" and _bound_observation(payload, phase_dir or Path(directory)):
                            _sanitize_observation(path, payload, values, update)
                            continue
                        markers = {}
                        if name == "raw" and path.match(FPM_RESOLVED_CONFIG_GLOB) and cell is not None:
                            markers = {
                                tuple(key.split(".")): val for key, val in cell.backend_policy.expected_markers.items()
                            }

                        def scrub(value, location=()):
                            if isinstance(value, str):
                                return value if markers.get(location) == value else redact(value, values)
                            if isinstance(value, list):
                                return [scrub(item, (*location, index)) for index, item in enumerate(value)]
                            if isinstance(value, dict):
                                if any(redact(key, values) != key for key in value):
                                    # Renaming keys can merge distinct entries.
                                    raise ValueError("private diagnostic key")
                                result = {key: scrub(item, (*location, key)) for key, item in value.items()}
                                for key, item in value.items():
                                    env_name = value.get("name", key) if key == "value" else key
                                    expected = keyed_values.get(env_name) if isinstance(env_name, str) else None
                                    if expected is not None and _matches_keyed_json_value(env_name, item, expected):
                                        result[key] = "<redacted>"
                                return result
                            return value

                        try:
                            redacted = scrub(payload)
                        except ValueError:
                            if markers:
                                from .database import _observed_backend_markers

                                try:
                                    redacted = _observed_backend_markers(cell, Path(directory))[path]
                                except (OSError, TypeError, ValueError, KeyError):
                                    # Readers must still reject configurations with a missing or mismatched marker.
                                    redacted = {}
                            else:
                                if update is None:
                                    path.unlink()
                                else:
                                    update(path, None)
                                continue
                        if redacted == payload:
                            continue
                        sanitized = json.dumps(redacted, ensure_ascii=False) + "\n"
                if sanitized != original:
                    if update is None:
                        path.write_text(sanitized)
                    else:
                        update(path, sanitized.encode())


def private_delivery_path(cell_dir):
    """Validate a saved private delivery before reading or reclaiming it."""
    cell_dir = Path(cell_dir).resolve()
    receipt = cell_dir / RECEIPT
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text())
    path = Path(saved["path"])
    prefix = "aisimulate-" + hashlib.sha256(str(cell_dir).encode()).hexdigest()[:20] + "-"
    if (
        not path.is_absolute()
        or path.is_symlink()
        or not re.fullmatch(re.escape(prefix) + r"[a-z0-9_]+", path.name)
        or path.is_relative_to(Path(saved["campaign"]).resolve())
    ):
        raise ValueError("invalid private delivery receipt")
    if path.exists() and (path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077):
        raise ValueError("private delivery requires caller-owned mode 0700")
    return path


def reclaim_delivery(cell_dir, *, update=None, keep_receipt=False):
    """Call only after verified teardown of this cell's owned resources."""
    path = private_delivery_path(cell_dir)
    if path is None:
        return
    receipt = Path(cell_dir).resolve() / RECEIPT
    if path.exists():
        shutil.rmtree(path)
    if keep_receipt:
        # A frozen repeatability sample includes the receipt in its manifest.
        return
    if update is None:
        receipt.unlink()
    else:
        update(receipt, None)


def discard_diagnostics(directory, *, keep=(), update=None, phase_dir=None):
    """Remove logs and config dumps that could not be sanitized."""
    for name in ("raw", "logs"):
        root = Path(directory) / name
        for path in root.rglob("*"):
            if path in keep or not (path.is_symlink() or path.is_file()):
                continue
            if name == "raw" and not path.is_symlink():
                if is_native_result(path):
                    continue
                if path.suffix == ".json":
                    try:
                        payload = json.loads(path.read_bytes())
                    except (OSError, ValueError):
                        pass
                    else:
                        if _bound_observation(payload, phase_dir or Path(directory)):
                            _sanitize_observation(path, payload, None, update)
                            continue
            if update is None:
                path.unlink()
            else:
                update(path, None)


def sanitize_recovered_diagnostics(directory, overrides, *, cell=None, environment=None, update=None, phase_dir=None):
    """Retain diagnostics only when all redaction values match their saved digests."""
    try:
        values = private_values(overrides, verify=True, environment=environment)
    except ValueError:
        # Recovery of native measurements does not require credentials. Without
        # verified values, retain only the verified, allowlisted backend markers.
        from .database import _observed_backend_markers
        from .runner import _atomic_json

        retained = set()
        try:
            projections = _observed_backend_markers(cell, Path(directory)) if cell is not None else {}
            for path, projection in projections.items():
                if update is None:
                    _atomic_json(path, projection)
                else:
                    update(path, (json.dumps(projection, indent=2, sort_keys=True) + "\n").encode())
                retained.add(path)
        finally:
            discard_diagnostics(directory, keep=retained, update=update, phase_dir=phase_dir)
    else:
        redact_diagnostics(directory, values, cell=cell, update=update, phase_dir=phase_dir)


class PrivateDelivery:
    """Receipt-backed staging survives process loss until verification and publication."""

    def __init__(self, campaign, cell_dir, *, root=None):
        campaign, self.cell_dir = Path(campaign).resolve(), Path(cell_dir).resolve()
        if (self.cell_dir / RECEIPT).exists():
            raise ValueError("reclaim abandoned private delivery after verified teardown before rendering")
        prefix = "aisimulate-" + hashlib.sha256(str(self.cell_dir).encode()).hexdigest()[:20] + "-"
        if root is None:
            # Keep Kubernetes results alongside the campaign on shared storage.
            # An existing campaign may grant write access only within its directory.
            try:
                self.name = tempfile.mkdtemp(prefix=prefix, dir=campaign.parent)
            except PermissionError:
                self.name = tempfile.mkdtemp(prefix=prefix, dir=_private_temp_parent(campaign))
        else:
            self.name = tempfile.mkdtemp(prefix=prefix, dir=root)
        from .runner import _atomic_json

        try:
            _atomic_json(self.cell_dir / RECEIPT, {"path": self.name, "campaign": str(campaign)})
        except Exception:
            Path(self.name).rmdir()
            raise

    def cleanup(self):
        reclaim_delivery(self.cell_dir)


class SlurmDelivery(PrivateDelivery):
    def __init__(self, campaign, cell_dir):
        campaign = Path(campaign).resolve()
        configured_root = os.environ.get("AISIMULATE_PRIVATE_DELIVERY_ROOT")
        if not configured_root:
            raise ValueError(
                "Slurm requires AISIMULATE_PRIVATE_DELIVERY_ROOT on shared storage readable by compute nodes"
            )
        root = Path(configured_root).expanduser().resolve()
        if root.is_relative_to(campaign):
            raise ValueError("private Slurm delivery root must be outside the campaign tree")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
            raise ValueError("private Slurm delivery root requires caller-owned mode 0700")
        super().__init__(campaign, cell_dir, root=root)


def probe_delivery_directory(campaign, cell_dir, executor):
    return SlurmDelivery(campaign, cell_dir) if executor == "slurm" else PrivateDelivery(campaign, cell_dir)


def _private_temp_parent(campaign):
    campaign = Path(campaign).resolve()
    scratch = Path(tempfile.gettempdir()).resolve()
    # TMPDIR may point into the campaign being archived.
    return campaign.parent if scratch.is_relative_to(campaign) else scratch


def private_temporary_directory(campaign, *, prefix):
    return tempfile.TemporaryDirectory(dir=_private_temp_parent(campaign), prefix=prefix)


def publish_private_diagnostics(
    source: Path,
    phase_dir: Path,
    sanitize,
    *,
    campaign_root: Path,
    runtime_dir: Path | None = None,
    publish_snapshot=None,
):
    """Snapshot privately, sanitize completely, then publish only sanitized bytes.

    Workers may still be writing after failed teardown. Sanitizing the live
    directory before copying it would allow a later write to bypass redaction.
    Neither sanitization nor private cleanup failure can expose these originals.
    """
    with private_temporary_directory(campaign_root, prefix="aisimulate-probe-diagnostics-") as temporary:
        snapshot = Path(temporary)

        def copy_files(origin, target, *, inputs=None, staged_file=None):
            if origin.is_symlink():
                raise ValueError("runtime diagnostics cannot contain symlinks")
            if not origin.exists():
                return
            for path in origin.rglob("*"):
                if path.is_symlink():
                    raise ValueError("runtime diagnostics cannot contain symlinks")
                # Rendered launch inputs already have retained, credential-free
                # copies. Preserve files produced by the runtime, not private
                # environment scripts copied into its working directory.
                if inputs is not None and (inputs / path.relative_to(origin)).exists():
                    continue
                if path.is_file():
                    destination = target / path.relative_to(origin)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if staged_file is None:
                        shutil.copy2(path, destination)
                    else:
                        shutil.copy2(path, staged_file)
                        os.replace(staged_file, destination)

        for name in ("raw", "logs"):
            copy_files(source / name, snapshot / name)
        allocation = source / "slurm-cpu-allocation.json"
        if allocation.is_file() and not allocation.is_symlink():
            shutil.copy2(allocation, snapshot / allocation.name)
        if runtime_dir is not None:
            copy_files(runtime_dir, snapshot / "logs" / "slurm-runtime", inputs=runtime_dir.parent)
        sanitize(snapshot)
        if publish_snapshot is None:
            # Repeatability supplies its report root on the destination filesystem,
            # outside the sample manifest. A host stop leaves only a complete
            # previous or new public file and the original private delivery.
            with tempfile.TemporaryDirectory(dir=campaign_root, prefix=".diagnostic-publication-") as staging:
                copy_files(snapshot, phase_dir, staged_file=Path(staging) / "file")
        else:
            publish_snapshot(snapshot)


def delivery_directory(campaign, cell_dir, executor):
    return (
        SlurmDelivery(campaign, cell_dir)
        if executor == "slurm"
        else private_temporary_directory(campaign, prefix="aisimulate-delivery-")
    )
