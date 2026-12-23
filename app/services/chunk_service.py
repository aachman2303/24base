import logging
from typing import Optional

from app.core.exceptions import (
    DimensionalityMismatchException,
    ResourceNotFoundException,
)
from app.domain.models import Chunk
from app.repositories.base import VectorRepository
from app.services.memory_manager import estimate_payload_bytes


class ChunkService:
    def __init__(
        self,
        repository: VectorRepository,
        index_service=None,
        memory_manager=None,
    ) -> None:
        self.repository = repository
        self.index_service = index_service
        self.memory_manager = memory_manager
        self.logger = logging.getLogger(self.__class__.__name__)

    def create_chunk(
        self,
        library_id: str,
        document_id: str,
        text: str,
        embedding: list[float],
        metadata: Optional[dict[str, str]] = None,
    ) -> Chunk:
        document = self.repository.get_document(document_id)
        if not document or document.library_id != library_id:
            raise ResourceNotFoundException("Document", document_id)

        self._validate_embedding_dimensions(library_id, embedding)

        clean_meta = metadata or {}
        if self.memory_manager:
            incoming = estimate_payload_bytes(text, embedding, clean_meta)
            self.memory_manager.enforce_budget(incoming_bytes=incoming)
            self.memory_manager.record_access(library_id)

        chunk = Chunk(
            document_id=document_id,
            text=text,
            embedding=embedding,
            metadata=clean_meta,
        )
        created = self.repository.create_chunk(chunk)
        if self.index_service:
            self.index_service.mark_dirty(library_id)
        self.logger.info("Chunk created: %s in document %s", created.id, document_id)
        return created

    def get_chunk(self, chunk_id: str) -> Chunk:
        chunk = self.repository.get_chunk(chunk_id)
        if not chunk:
            raise ResourceNotFoundException("Chunk", chunk_id)
        return chunk

    def list_chunks(self, library_id: str) -> list[Chunk]:
        if self.memory_manager:
            self.memory_manager.record_access(library_id)
        return self.repository.list_chunks(library_id)

    def update_chunk(
        self,
        chunk_id: str,
        text: Optional[str] = None,
        embedding: Optional[list[float]] = None,
        metadata: Optional[dict[str, str]] = None,
    ) -> Chunk:
        chunk = self.get_chunk(chunk_id)
        document = self.repository.get_document(chunk.document_id)
        library_id = document.library_id if document else None

        if embedding is not None and library_id:
            self._validate_embedding_dimensions(library_id, embedding)

        new_text = text if text is not None else chunk.text
        new_emb = embedding if embedding is not None else chunk.embedding
        new_meta = metadata if metadata is not None else chunk.metadata

        if self.memory_manager:
            old_bytes = estimate_payload_bytes(
                chunk.text, chunk.embedding, chunk.metadata
            )
            new_bytes = estimate_payload_bytes(new_text, new_emb, new_meta)
            delta = max(0, new_bytes - old_bytes)
            if delta > 0:
                self.memory_manager.enforce_budget(incoming_bytes=delta)
            if library_id:
                self.memory_manager.record_access(library_id)

        chunk.text = new_text
        chunk.embedding = new_emb
        chunk.metadata = new_meta

        updated = self.repository.update_chunk(chunk)
        if self.index_service and library_id:
            self.index_service.mark_dirty(library_id)
        self.logger.info("Chunk updated: %s", updated.id)
        return updated

    def delete_chunk(self, chunk_id: str) -> None:
        chunk = self.repository.get_chunk(chunk_id)
        library_id = None
        if chunk:
            doc = self.repository.get_document(chunk.document_id)
            if doc:
                library_id = doc.library_id
        self.repository.delete_chunk(chunk_id)
        if self.index_service and library_id:
            self.index_service.mark_dirty(library_id)
        self.logger.info("Chunk deleted: %s", chunk_id)

    def _validate_embedding_dimensions(
        self,
        library_id: str,
        embedding: list[float],
    ) -> None:
        if not embedding:
            return

        library = self.repository.get_library(library_id)
        if not library:
            return

        if library.embedding_dim is not None:
            if len(embedding) != library.embedding_dim:
                raise DimensionalityMismatchException(
                    library.embedding_dim, len(embedding)
                )
        else:
            library.embedding_dim = len(embedding)
            self.repository.update_library(library)
            self.logger.info(
                "Set library %s embedding_dim to %d", library_id, len(embedding)
            )
