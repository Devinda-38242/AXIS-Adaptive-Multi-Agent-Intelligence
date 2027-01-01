"""Resolve dataset-backed workflow data as node-local runtime state."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.agentic.tools.data_ingestion_tools import load_dataset
from app.agentic.tools.data_processing_tools import clean_dataset
from app.db.session import SessionLocal
from app.services.datasets import DatasetNotFoundError, DatasetService

dataset_service = DatasetService()


def dataframe_for_node(
    state: dict[str, Any],
    *,
    apply_processing: bool = True,
) -> pd.DataFrame | None:
    """Return a node-local dataframe without storing it in graph state.

    Dataset catalogue references are re-resolved for every node using the
    workflow's authenticated owner. The durable graph state contains only the
    ID and compact metadata; dataframe instances live only for one node call.
    """

    dataset_id = state.get("dataset_id")
    if dataset_id:
        user_id = state.get("user_id")
        if not isinstance(user_id, str) or not user_id:
            raise DatasetNotFoundError
        with SessionLocal() as db:
            dataframe, _metadata = dataset_service.load_owned_dataset(
                db,
                dataset_id=dataset_id,
                user_id=user_id,
            )
        if apply_processing and state.get("data_processing_result") is not None:
            options = state.get("processing_options", {})
            dataframe, _report = clean_dataset(
                dataframe,
                remove_duplicates=options.get("remove_duplicates", True),
                missing_strategy=options.get("missing_strategy", "none"),
            )
        return dataframe

    processed = state.get("processed_df")
    if processed is not None:
        return processed
    original = state.get("original_df")
    if original is not None:
        return original

    dataset_reference = state.get("dataset_reference")
    if isinstance(dataset_reference, str) and dataset_reference:
        dataframe, _metadata = load_dataset(dataset_reference)
        if apply_processing and state.get("data_processing_result") is not None:
            options = state.get("processing_options", {})
            dataframe, _report = clean_dataset(
                dataframe,
                remove_duplicates=options.get("remove_duplicates", True),
                missing_strategy=options.get("missing_strategy", "none"),
            )
        return dataframe
    return None
