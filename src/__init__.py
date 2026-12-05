"""Modular package for bilingual disaster post severity classification and RAG advisory."""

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
