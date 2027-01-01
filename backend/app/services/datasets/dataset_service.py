from __future__ import annotations

import logging
import os
import re
import zipfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agentic.tools.data_ingestion_tools import load_dataset
from app.agentic.tools.dataset_profiling_tools import profile_dataset
from app.core.config import settings
from app.db.models import Dataset

logger = logging.getLogger(__name__)


class DatasetNotFoundError(Exception):
    """Dataset is missing or does not belong to the current user."""


class DatasetService:
    """Owns validated dataset files and their user-scoped metadata."""

    @staticmethod
    def storage_root() -> Path:
        root = Path(settings.DATASET_STORAGE_DIR).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    @classmethod
    def storage_path(cls, storage_name: str) -> Path:
        root = cls.storage_root()
        path = (root / storage_name).resolve()
        if path.parent != root or path.name != storage_name:
            raise ValueError("Invalid dataset storage reference.")
        return path

    @staticmethod
    def validate_file_content(path: Path, file_format: str) -> None:
        """Reject extension/content mismatches before pandas parses a file."""
        if file_format == "csv":
            try:
                content = path.read_bytes()
                if b"\x00" in content:
                    raise ValueError("The uploaded file is not a valid CSV dataset.")
                content.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError("CSV files must use UTF-8 text encoding.") from exc
            return

        if file_format != "xlsx":
            raise ValueError("Only CSV and XLSX files are supported.")
        if not zipfile.is_zipfile(path):
            raise ValueError("The uploaded file is not a valid XLSX workbook.")
        try:
            with zipfile.ZipFile(path) as workbook:
                names = set(workbook.namelist())
                if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
                    raise ValueError("The uploaded file is not a valid XLSX workbook.")
                if sum(item.file_size for item in workbook.infolist()) > 250 * 1024 * 1024:
                    raise ValueError("The XLSX workbook expands beyond the supported size.")
        except (OSError, zipfile.BadZipFile) as exc:
            raise ValueError("The uploaded file is not a valid XLSX workbook.") from exc

    @staticmethod
    def safe_display_name(filename: str | None, file_format: str) -> str:
        candidate = (filename or "").replace("\\", "/").split("/")[-1]
        candidate = re.sub(r"[\x00-\x1f\x7f]", "", candidate).strip()
        if not candidate:
            candidate = f"dataset.{file_format}"
        return candidate[:255]

    def create_from_upload(
        self,
        db: Session,
        *,
        user_id: str,
        temporary_path: Path,
        filename: str | None,
        file_format: str,
        size_bytes: int,
    ) -> Dataset:
        self.validate_file_content(temporary_path, file_format)
        _dataframe, metadata = load_dataset(str(temporary_path))
        dataset_id = str(uuid4())
        storage_name = f"{uuid4().hex}.{file_format}"
        final_path = self.storage_path(storage_name)
        os.replace(temporary_path, final_path)
        dataset = Dataset(
            id=dataset_id,
            user_id=user_id,
            name=self.safe_display_name(filename, file_format),
            file_format=file_format,
            storage_name=storage_name,
            size_bytes=size_bytes,
            row_count=int(metadata["rows"]),
            column_count=int(metadata["column_count"]),
            processing_status="ready",
        )
        try:
            db.add(dataset)
            db.commit()
            db.refresh(dataset)
        except Exception:
            db.rollback()
            final_path.unlink(missing_ok=True)
            raise
        return dataset

    @staticmethod
    def get_owned(db: Session, *, dataset_id: str, user_id: str) -> Dataset:
        dataset = db.scalar(
            select(Dataset).where(Dataset.id == dataset_id, Dataset.user_id == user_id)
        )
        if dataset is None:
            raise DatasetNotFoundError
        return dataset

    def list_owned(
        self,
        db: Session,
        *,
        user_id: str,
        offset: int,
        limit: int,
        search: str | None = None,
        file_format: str | None = None,
        processing_status: str | None = None,
    ) -> tuple[list[Dataset], int]:
        statement = select(Dataset).where(Dataset.user_id == user_id)
        if search:
            statement = statement.where(Dataset.name.ilike(f"%{search.strip()}%"))
        if file_format:
            statement = statement.where(Dataset.file_format == file_format)
        if processing_status:
            statement = statement.where(Dataset.processing_status == processing_status)
        total = db.scalar(select(func.count()).select_from(statement.subquery())) or 0
        items = list(
            db.scalars(
                statement.order_by(Dataset.created_at.desc(), Dataset.id.desc())
                .offset(offset)
                .limit(limit)
            ).all()
        )
        return items, int(total)

    def load_owned_dataframe(self, dataset: Dataset) -> pd.DataFrame:
        path = self.storage_path(dataset.storage_name)
        if not path.is_file():
            raise FileNotFoundError("Stored dataset file is unavailable.")
        dataframe, _metadata = load_dataset(str(path))
        return dataframe

    def ensure_owned_dataset_available(
        self,
        db: Session,
        *,
        dataset_id: str,
        user_id: str,
    ) -> None:
        """Check ownership and durable file presence without loading its data."""

        dataset = self.get_owned(db, dataset_id=dataset_id, user_id=user_id)
        if not self.storage_path(dataset.storage_name).is_file():
            raise DatasetNotFoundError

    def load_owned_dataset(
        self,
        db: Session,
        *,
        dataset_id: str,
        user_id: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Resolve an owned catalogue record before reading its stored file."""

        dataset = self.get_owned(db, dataset_id=dataset_id, user_id=user_id)
        try:
            dataframe = self.load_owned_dataframe(dataset)
        except FileNotFoundError as exc:
            raise DatasetNotFoundError from exc

        metadata = {
            "dataset_id": dataset.id,
            "file_name": dataset.name,
            "file_format": dataset.file_format,
            "file_size_bytes": dataset.size_bytes,
            "rows": len(dataframe),
            "column_count": len(dataframe.columns),
            "columns": [str(column) for column in dataframe.columns],
            "ingestion_successful": True,
        }
        return dataframe, metadata

    def preview(
        self, dataset: Dataset, *, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        dataframe = self.load_owned_dataframe(dataset)
        columns = [
            {"name": str(column), "data_type": str(dataframe[column].dtype)}
            for column in dataframe.columns
        ]
        rows: list[dict[str, Any]] = []
        for row in dataframe.iloc[offset : offset + limit].to_dict(orient="records"):
            safe_row: dict[str, Any] = {}
            for key, value in row.items():
                if pd.isna(value):
                    value = None
                elif hasattr(value, "item"):
                    value = value.item()
                elif hasattr(value, "isoformat"):
                    value = value.isoformat()
                safe_row[str(key)] = value
            rows.append(safe_row)
        return rows, columns

    def profile(self, dataset: Dataset) -> dict[str, Any]:
        return profile_dataset(self.load_owned_dataframe(dataset))

    def delete_owned(self, db: Session, *, dataset_id: str, user_id: str) -> None:
        dataset = self.get_owned(db, dataset_id=dataset_id, user_id=user_id)
        source = self.storage_path(dataset.storage_name)
        trash_root = self.storage_root() / ".trash"
        trash_root.mkdir(exist_ok=True)
        staged = trash_root / f"{uuid4().hex}.{dataset.file_format}"
        if source.exists():
            os.replace(source, staged)
        try:
            db.delete(dataset)
            db.commit()
        except Exception:
            db.rollback()
            if staged.exists():
                os.replace(staged, source)
            raise
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            logger.exception("Unable to remove staged dataset file after record deletion.")

