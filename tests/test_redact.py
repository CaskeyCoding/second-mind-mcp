"""Secret and PII redaction tests using runtime-assembled synthetic tokens."""
from __future__ import annotations

from second_mind import redact


def _fakes() -> dict[str, str]:
    return {
        "aws-access-key-id": "AKIA" + "1234567890ABCDEF",
        "aws-secret-access-key": "aws_secret_access_key=" + ("A" * 40),
        "github-pat-classic": "ghp_" + ("a" * 36),
        "github-pat-fine": "github_pat_" + ("b" * 30),
        "github-oauth": "gho_" + ("c" * 36),
        "anthropic-key": "sk-ant-" + ("d" * 24),
        "openai-key": "sk-" + ("e" * 24),
        "slack-token": "xoxb-" + ("1" * 14),
        "google-api-key": "AIza" + ("f" * 35),
        "jwt": "eyJ" + "abcdef" + "." + "ghijkl" + "." + "mnopqr",
        "bearer-token": "Authorization: Bearer " + "sometoken123456",
        "ntfy-topic-url": "https://ntfy.sh/" + "mytopic_abc123",
        "private-key-block": (
            "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIabc\n-----END " + "RSA PRIVATE KEY-----"
        ),
        "pgp-private-key-block": (
            "-----BEGIN "
            + "PGP PRIVATE KEY BLOCK-----\nlQOYBF"
            + ("g" * 20)
            + "\n-----END "
            + "PGP PRIVATE KEY BLOCK-----"
        ),
        "aws-session-token": "aws_session_token=" + "FwoGZXIvYXdzE" + ("h" * 120),
        "github-app-token": "ghu_" + ("i" * 36),
        "conn-string-credentials": (
            "postgres://svc_user:" + "s3cr3t" + "p4ssw0rd" + "@db.example.com:5432/app"
        ),
        "generic-secret-assignment": 'api_key="' + "A1b2C3d4" + "E5f6G7h8" + '"',
        "us-phone": "212-555-0142",
        "email-address": "jane.doe@example.com",
        "us-street-address": "742 Evergreen Terrace",
    }


def test_every_rule_has_coverage_and_redacts():
    fakes = _fakes()
    assert set(fakes) == set(redact.RULE_IDS)
    for rule_id, sample in fakes.items():
        red, counts = redact.redact(sample)
        assert rule_id in counts, f"{rule_id} did not trigger"
        assert f"[REDACTED:{rule_id}]" in red


def test_clean_text_and_placeholders_untouched():
    samples = [
        "Use SQLite WAL mode for local indexing.",
        "api_key=<your-api-key-here>",
        "token=${GITHUB_TOKEN}",
        "secret=placeholder_value_for_docs",
        "version 10.2.3 on 203.0.113.42",
        "eslint@8.5.0 and user@localhost",
        "disk-" + ("a" * 24),
    ]
    for sample in samples:
        red, counts = redact.redact(sample)
        assert counts == {}
        assert red == sample


def test_connection_string_preserves_host_and_redacts_credentials():
    raw = "connect to postgres://admin:" + "superSecret" + "Pass99" + "@db.example.com:5432/app"
    red, counts = redact.redact(raw)
    assert counts.get("conn-string-credentials") == 1
    assert "@db.example.com:5432/app" in red
    assert ("superSecret" + "Pass99") not in red
