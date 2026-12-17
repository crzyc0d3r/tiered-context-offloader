"""Practical real-world use cases exercising tiered_context_offloader."""

from __future__ import annotations

from typing import Any

from ._common import validate_strict_int
from .compliance_audit_session import (
    AuditExhibitSpec,
    default_audit_exhibits,
    evaluate_compliance_oracle,
    rank_audit_exhibits,
    run_compliance_audit_session,
)
from .incident_log_triage import (
    IncidentServiceSpec,
    TriageFinding,
    default_incident_services,
    evaluate_triage_oracle,
    rank_triage_findings,
    run_incident_log_triage,
)
from .multi_file_migration import (
    MigrationModuleSpec,
    default_migration_modules,
    evaluate_migration_oracle,
    prioritize_migration_modules,
    run_multi_file_migration,
)

USE_CASE_SPECS: tuple[dict[str, str], ...] = (
    {
        "slug": "incident_log_triage",
        "title": "Production Incident Forensics & Multi-Service Log Triage",
        "summary": (
            "Offloads oversized multi-service crash-loop logs with SHA-256 deduplication, "
            "recovers buried correlation IDs via handle-scoped grep and line-range reads, "
            "and ranks triage findings by incident severity."
        ),
        "module": "use_cases/incident_log_triage.py",
    },
    {
        "slug": "multi_file_migration",
        "title": "Multi-File Codebase Refactoring & Migration Session",
        "summary": (
            "Evicts historical write/edit/patch tool-call payloads to SHA-256 path pointers "
            "before summarization, keeps recent edits verbatim, and preserves workspace file "
            "pointers, migration checklists, and test-failure handles across compaction."
        ),
        "module": "use_cases/multi_file_migration.py",
    },
    {
        "slug": "compliance_audit_session",
        "title": "Long-Horizon Compliance & Contract Audit Under Multi-Cycle Compaction",
        "summary": (
            "Sustains 3+ consecutive Stage-3 compaction cycles over multi-wave vendor "
            "contract exhibits and parallel control checks while preserving the audit "
            "mandate, open/cleared checklist states, and 100% clause-evidence recovery."
        ),
        "module": "use_cases/compliance_audit_session.py",
    },
)


def run_all_use_cases(*, seed: int = 42) -> dict[str, Any]:
    """Run all practical use cases deterministically and return fresh structured results."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    return {
        "use_cases": [
            run_incident_log_triage(seed=validated_seed),
            run_multi_file_migration(seed=validated_seed),
            run_compliance_audit_session(seed=validated_seed),
        ]
    }


__all__ = [
    "AuditExhibitSpec",
    "IncidentServiceSpec",
    "MigrationModuleSpec",
    "TriageFinding",
    "USE_CASE_SPECS",
    "default_audit_exhibits",
    "default_incident_services",
    "default_migration_modules",
    "evaluate_compliance_oracle",
    "evaluate_migration_oracle",
    "evaluate_triage_oracle",
    "prioritize_migration_modules",
    "rank_audit_exhibits",
    "rank_triage_findings",
    "run_all_use_cases",
    "run_compliance_audit_session",
    "run_incident_log_triage",
    "run_multi_file_migration",
]
