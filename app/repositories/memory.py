from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.core import ReaderWriterLock, settings
from app.domain.models import Chunk, Document, Library
from app.repositories.base import VectorRepository
from app.vector_index.vectorized import pack_float32, unpack_float32


class InMemoryRepository(VectorRepository):
    def __init__(self, spill_dir: Optional[Path] = None) -> None:
        self._libraries: dict[str, Library] = {}
        self._documents: dict[str, Document] = {}
        self._chunks: dict[str, Chunk] = {}
        self._spilled: dict[str, Path] = {}
        self._spill_dir = (spill_dir or (settings.data_dir / "spill")).resolve()
        self.spill_reloads_total: int = 0
        self._rw = ReaderWriterLock()

    def _hydrate_unlocked(self, chunk: Chunk) -> Chunk:
        """Transparently fault a spilled float32 vector back into RAM on access."""
        if chunk.id in self._spilled and not chunk.embedding:
            path = self._spilled[chunk.id]
            if path.exists():
                chunk.embedding = unpack_float32(path.read_bytes())
                self.spill_reloads_total += 1
        return chunk

    def spill_chunk_vector(self, chunk_id: str) -> int:
        """Spill a chunk's embedding to compact binary `.f32` file and free RAM."""
        with self._rw.write_lock():
            chunk = self._chunks.get(chunk_id)
            if chunk is None or not chunk.embedding:
                return 0
            raw = pack_float32(chunk.embedding)
            freed_est = len(chunk.embedding) * 28 + 64
            self._spill_dir.mkdir(parents=True, exist_ok=True)
            target = self._spill_dir / f"{chunk_id}.f32"
            target.write_bytes(raw)
            chunk.embedding = []
            self._spilled[chunk_id] = target
            return freed_est

    def spill_stats(self) -> dict[str, int]:
        with self._rw.read_lock():
            disk_bytes = sum(
                p.stat().st_size for p in self._spilled.values() if p.exists()
            )
            spilled_count = len(self._spilled)
            hot_count = sum(
                1 for c in self._chunks.values() if bool(c.embedding)
            )
            return {
                "hot_chunks": hot_count,
                "spilled_chunks": spilled_count,
                "spill_bytes_on_disk": disk_bytes,
                "spill_reloads_total": self.spill_reloads_total,
            }

    def create_library(self, library: Library) -> Library:
        with self._rw.write_lock():
            self._libraries[library.id] = library
            return library

    def get_library(self, library_id: str) -> Optional[Library]:
        with self._rw.read_lock():
            return self._libraries.get(library_id)

    def list_libraries(self) -> list[Library]:
        with self._rw.read_lock():
            return list(self._libraries.values())

    def update_library(self, library: Library) -> Library:
        with self._rw.write_lock():
            self._libraries[library.id] = library
            return library

    def delete_library(self, library_id: str) -> None:
        with self._rw.write_lock():
            doc_ids = {
                d.id for d in self._documents.values() if d.library_id == library_id
            }
            chunks_to_delete = [
                c.id for c in self._chunks.values() if c.document_id in doc_ids
            ]
            for chunk_id in chunks_to_delete:
                self._remove_spill_unlocked(chunk_id)
                del self._chunks[chunk_id]
            for doc_id in doc_ids:
                del self._documents[doc_id]
            self._libraries.pop(library_id, None)

    def _remove_spill_unlocked(self, chunk_id: str) -> None:
        path = self._spilled.pop(chunk_id, None)
        if path and path.exists():
            try:
                path.unlink()
            except OSError:
                pass

    def create_document(self, document: Document) -> Document:
        with self._rw.write_lock():
            self._documents[document.id] = document
            return document

    def get_document(self, document_id: str) -> Optional[Document]:
        with self._rw.read_lock():
            return self._documents.get(document_id)

    def list_documents(self, library_id: str) -> list[Document]:
        with self._rw.read_lock():
            return [d for d in self._documents.values() if d.library_id == library_id]

    def update_document(self, document: Document) -> Document:
        with self._rw.write_lock():
            self._documents[document.id] = document
            return document

    def delete_document(self, document_id: str) -> None:
        with self._rw.write_lock():
            chunks_to_delete = [
                c.id for c in self._chunks.values() if c.document_id == document_id
            ]
            for chunk_id in chunks_to_delete:
                self._remove_spill_unlocked(chunk_id)
                del self._chunks[chunk_id]
            self._documents.pop(document_id, None)

    def create_chunk(self, chunk: Chunk) -> Chunk:
        with self._rw.write_lock():
            self._chunks[chunk.id] = chunk
            return chunk

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        with self._rw.read_lock():
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                return None
            return self._hydrate_unlocked(chunk)

    def list_chunks(self, library_id: str, hydrate: bool = True) -> list[Chunk]:
        with self._rw.read_lock():
            doc_ids = {
                d.id for d in self._documents.values() if d.library_id == library_id
            }
            chunks = [c for c in self._chunks.values() if c.document_id in doc_ids]
            if hydrate:
                for c in chunks:
                    self._hydrate_unlocked(c)
            return chunks

    def update_chunk(self, chunk: Chunk) -> Chunk:
        with self._rw.write_lock():
            if chunk.embedding:
                self._remove_spill_unlocked(chunk.id)
            self._chunks[chunk.id] = chunk
            return chunk

    def delete_chunk(self, chunk_id: str) -> None:
        with self._rw.write_lock():
            self._remove_spill_unlocked(chunk_id)
            self._chunks.pop(chunk_id, None)

    def clear(self) -> None:
        """Remove all in-memory entities (used during restart simulation)."""
        with self._rw.write_lock():
            self._libraries.clear()
            self._documents.clear()
            self._chunks.clear()
            self._spilled.clear()

    def counts(self) -> dict[str, int]:
        with self._rw.read_lock():
            return {
                "libraries": len(self._libraries),
                "documents": len(self._documents),
                "chunks": len(self._chunks),
            }

    def snapshot(self) -> dict[str, list[dict]]:
        with self._rw.read_lock():
            # Ensure spilled vectors are hydrated into durable snapshot JSON
            for c in self._chunks.values():
                self._hydrate_unlocked(c)
            return {
                "libraries": [lib.model_dump() for lib in self._libraries.values()],
                "documents": [d.model_dump() for d in self._documents.values()],
                "chunks": [c.model_dump() for c in self._chunks.values()],
            }

    def prepare_snapshot(
        self, data: dict[str, list[dict]]
    ) -> tuple[dict[str, Library], dict[str, Document], dict[str, Chunk]]:
        """Parse snapshot dicts into fresh off-lock entity dictionaries."""
        new_libraries = {
            lib_dict["id"]: Library(**lib_dict)
            for lib_dict in data.get("libraries", [])
        }
        new_documents = {
            d["id"]: Document(**d) for d in data.get("documents", [])
        }
        new_chunks = {c["id"]: Chunk(**c) for c in data.get("chunks", [])}
        return new_libraries, new_documents, new_chunks

    def swap_prepared_unlocked(
        self,
        libraries: dict[str, Library],
        documents: dict[str, Document],
        chunks: dict[str, Chunk],
    ) -> None:
        """Atomically rebind live entity dictionaries (caller must hold write_lock)."""
        self._libraries = libraries
        self._documents = documents
        self._chunks = chunks
        self._spilled = {}

    def swap_prepared(
        self,
        libraries: dict[str, Library],
        documents: dict[str, Document],
        chunks: dict[str, Chunk],
    ) -> None:
        """Atomically rebind live entity dictionaries under write lock."""
        with self._rw.write_lock():
            self.swap_prepared_unlocked(libraries, documents, chunks)

    def load_snapshot(self, data: dict[str, list[dict]]) -> None:
        new_libraries, new_documents, new_chunks = self.prepare_snapshot(data)
        self.swap_prepared(new_libraries, new_documents, new_chunks)

    def clone(self) -> "InMemoryRepository":
        snap = self.snapshot()
        copy_repo = InMemoryRepository(spill_dir=self._spill_dir)
        copy_repo.load_snapshot(snap)
        return copy_repo
