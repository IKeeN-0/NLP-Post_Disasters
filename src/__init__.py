"""Modular package for bilingual disaster post severity classification and RAG advisory."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.classifier import DisasterSeverityClassifier
    from src.emergency_contacts import get_emergency_contacts, get_emergency_contacts_list
    from src.preprocessing import (
        SEVERITY_MAP,
        clean_text,
        load_dataset_splits,
        map_severity,
        resolve_dataset_dir,
    )
    from src.rag import DisasterAdvisor

__all__ = [
    "SEVERITY_MAP",
    "clean_text",
    "map_severity",
    "resolve_dataset_dir",
    "load_dataset_splits",
    "get_emergency_contacts",
    "get_emergency_contacts_list",
    "DisasterSeverityClassifier",
    "DisasterAdvisor",
]


def __getattr__(name: str):
    if name in {"SEVERITY_MAP", "clean_text", "map_severity", "resolve_dataset_dir", "load_dataset_splits"}:
        from src import preprocessing
        return getattr(preprocessing, name)
    if name in {"get_emergency_contacts", "get_emergency_contacts_list"}:
        from src import emergency_contacts
        return getattr(emergency_contacts, name)
    if name == "DisasterSeverityClassifier":
        from src.classifier import DisasterSeverityClassifier
        return DisasterSeverityClassifier
    if name == "DisasterAdvisor":
        from src.rag import DisasterAdvisor
        return DisasterAdvisor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
