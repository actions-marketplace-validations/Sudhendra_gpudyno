"""Canonical SHA-256 hashing and Ed25519 detached signing for gpudyno receipts.

Uses `cryptography` when installed, and falls back to the system `openssl` CLI
(Ed25519 supported natively on modern OpenSSL 1.1.1+ / 3.x / 4.x).
Strictly separates unkeyed integrity digests (`digest_valid`) from real
asymmetric Ed25519 signatures (`ed25519_signature_valid`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def canonical_payload_bytes(receipt: dict[str, Any]) -> bytes:
    """Serialize a receipt deterministically, excluding the `integrity` envelope."""
    payload = {k: v for k, v in receipt.items() if k != "integrity"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_canonical_sha256(receipt: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over all non-integrity fields."""
    return hashlib.sha256(canonical_payload_bytes(receipt)).hexdigest()


def _has_cryptography() -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: F401

        return True
    except Exception:
        return False


def generate_ed25519_keypair(private_key_path: Path, public_key_path: Path | None = None) -> tuple[Path, Path]:
    """Generate a PEM-encoded Ed25519 keypair for signing gpudyno dyno receipts."""
    priv_p = Path(private_key_path)
    pub_p = Path(public_key_path) if public_key_path is not None else priv_p.with_suffix(".pub.pem")
    priv_p.parent.mkdir(parents=True, exist_ok=True)
    pub_p.parent.mkdir(parents=True, exist_ok=True)

    if _has_cryptography():
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.generate()
        priv_pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        priv_p.write_bytes(priv_pem)
        pub_p.write_bytes(pub_pem)
        return priv_p, pub_p

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("Ed25519 key generation requires either `cryptography` package or `openssl` CLI.")

    subprocess.run(
        [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(priv_p)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [openssl, "pkey", "-in", str(priv_p), "-pubout", "-out", str(pub_p)],
        check=True,
        capture_output=True,
        text=True,
    )
    return priv_p, pub_p


def _ed25519_sign_bytes(data: bytes, private_key_path: Path) -> tuple[str, str]:
    """Return (base64_signature, public_key_pem)."""
    priv_p = Path(private_key_path)
    if _has_cryptography():
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        key = serialization.load_pem_private_key(priv_p.read_bytes(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError(f"Key at {priv_p} is not an Ed25519 private key.")
        sig = key.sign(data)
        pub_pem = key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")
        return base64.b64encode(sig).decode("ascii"), pub_pem

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("Ed25519 signing requires either `cryptography` package or `openssl` CLI.")

    with tempfile.TemporaryDirectory(prefix="gpudyno_sign_") as td:
        td_path = Path(td)
        msg_path = td_path / "payload.bin"
        sig_path = td_path / "payload.sig"
        msg_path.write_bytes(data)
        subprocess.run(
            [
                openssl,
                "pkeyutl",
                "-sign",
                "-inkey",
                str(priv_p),
                "-rawin",
                "-in",
                str(msg_path),
                "-out",
                str(sig_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        pub_res = subprocess.run(
            [openssl, "pkey", "-in", str(priv_p), "-pubout"],
            check=True,
            capture_output=True,
            text=True,
        )
        sig_b64 = base64.b64encode(sig_path.read_bytes()).decode("ascii")
        return sig_b64, pub_res.stdout


def _ed25519_verify_bytes(data: bytes, sig_b64: str, public_key_pem: str) -> bool:
    try:
        sig = base64.b64decode(sig_b64.encode("ascii"), validate=True)
    except Exception:
        return False

    if _has_cryptography():
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        try:
            pub = serialization.load_pem_public_key(public_key_pem.encode("utf-8"))
            if not isinstance(pub, Ed25519PublicKey):
                return False
            pub.verify(sig, data)
            return True
        except Exception:
            return False

    openssl = shutil.which("openssl")
    if not openssl:
        return False

    with tempfile.TemporaryDirectory(prefix="gpudyno_vfy_") as td:
        td_path = Path(td)
        msg_path = td_path / "payload.bin"
        sig_path = td_path / "payload.sig"
        pub_path = td_path / "key.pub.pem"
        msg_path.write_bytes(data)
        sig_path.write_bytes(sig)
        pub_path.write_text(public_key_pem, encoding="utf-8")
        res = subprocess.run(
            [
                openssl,
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(pub_path),
                "-rawin",
                "-in",
                str(msg_path),
                "-sigfile",
                str(sig_path),
            ],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0


def attach_integrity(
    receipt: dict[str, Any],
    private_key_path: Path | None = None,
    signer_id: str | None = None,
) -> dict[str, Any]:
    """Attach canonical SHA-256 digest and optional Ed25519 signature envelope."""
    data = canonical_payload_bytes(receipt)
    sha = hashlib.sha256(data).hexdigest()
    envelope: dict[str, Any] = {
        "canonical_sha256": sha,
        "signing_mode": "sha256_digest_only",
    }
    if private_key_path is not None:
        sig_b64, pub_pem = _ed25519_sign_bytes(data, private_key_path)
        pub_fp = hashlib.sha256(pub_pem.encode("utf-8")).hexdigest()[:16]
        envelope.update(
            {
                "signing_mode": "ed25519",
                "ed25519_signature_b64": sig_b64,
                "public_key_pem": pub_pem,
                "public_key_fingerprint": pub_fp,
                "signer_id": signer_id or f"ed25519:{pub_fp}",
            }
        )
    out = dict(receipt)
    out["integrity"] = envelope
    return out


def verify_receipt_integrity(
    receipt: dict[str, Any],
    expected_public_key_pem: str | None = None,
) -> dict[str, Any]:
    """Verify both canonical SHA-256 digest and optional Ed25519 detached signature."""
    integrity = receipt.get("integrity")
    data = canonical_payload_bytes(receipt)
    computed_sha = hashlib.sha256(data).hexdigest()

    if not isinstance(integrity, dict):
        return {
            "computed_sha256": computed_sha,
            "digest_valid": False,
            "signing_mode": "none",
            "ed25519_signature_valid": None,
            "trusted_key_match": None,
        }

    embedded_sha = integrity.get("canonical_sha256") or integrity.get("sha256")
    digest_valid = bool(embedded_sha and embedded_sha == computed_sha)
    signing_mode = str(integrity.get("signing_mode") or ("ed25519" if integrity.get("ed25519_signature_b64") else "sha256_digest_only"))

    ed25519_valid: bool | None = None
    trusted_key_match: bool | None = None
    sig_b64 = integrity.get("ed25519_signature_b64")
    pub_pem = expected_public_key_pem or integrity.get("public_key_pem")

    if signing_mode == "ed25519" or sig_b64:
        if sig_b64 and pub_pem:
            ed25519_valid = _ed25519_verify_bytes(data, str(sig_b64), str(pub_pem))
            if expected_public_key_pem is not None and integrity.get("public_key_pem"):
                trusted_key_match = (
                    expected_public_key_pem.strip() == str(integrity.get("public_key_pem")).strip()
                )
            elif expected_public_key_pem is not None:
                trusted_key_match = ed25519_valid
        else:
            ed25519_valid = False

    return {
        "computed_sha256": computed_sha,
        "digest_valid": digest_valid,
        "signing_mode": signing_mode,
        "ed25519_signature_valid": ed25519_valid,
        "trusted_key_match": trusted_key_match,
    }
