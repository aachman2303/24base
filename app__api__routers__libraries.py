import time

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.core.exceptions import (
    DimensionalityMismatchException,
    InvalidAlgorithmException,
    InvalidMetricException,
    MemoryLimitExceededException,
    ReplicaUnavailableException,
    ResourceNotFoundException,
)
from app.core.security import require_api_key
from app.domain.dto import (
    ChunkDTO,
    CreateChunkDTO,
    CreateDocumentDTO,
    CreateLibraryDTO,
    DocumentDTO,
    IndexBuildRequestDTO,
    IndexInfoDTO,
    LibraryDTO,
    SearchRequestDTO,
    SearchResponseDTO,
    SearchResultItemDTO,
    UpdateChunkDTO,
    UpdateDocumentDTO,
    UpdateLibraryDTO,
)
from app.domain.dto.schemas import QueryPlanDTO
from app.services import VectorDBService, get_service

router = APIRouter()


def _to_library_dto(lib) -> LibraryDTO:
    return LibraryDTO(
        id=lib.id,
        name=lib.name,
        description=lib.description,
        metadata=lib.metadata,
        embedding_dim=lib.embedding_dim,
    )


def _to_index_dto(info: dict) -> IndexInfoDTO:
    return IndexInfoDTO(
        library_id=info["library_id"],
        algorithm=info["algorithm"],
        metric=info["metric"],
        dirty=bool(info.get("dirty", False)),
        chunk_count=int(info.get("chunk_count", 0)),
        version=int(info.get("version", 0)),
        last_built_at=info.get("last_built_at"),
        estimated_bytes=int(info.get("estimated_bytes", 0)),
        inverted_fields=list(info.get("inverted_fields", [])),
        posting_lists_count=int(info.get("posting_lists_count", 0)),
    )


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=LibraryDTO,
    dependencies=[Depends(require_api_key)],
)
def create_library(
    payload: CreateLibraryDTO,
    service: VectorDBService = Depends(get_service),
) -> LibraryDTO:
    lib = service.libraries.create_library(
        payload.name, payload.description, payload.metadata
    )
    return _to_library_dto(lib)


@router.get("/", response_model=list[LibraryDTO])
def list_libraries(service: VectorDBService = Depends(get_service)) -> list[LibraryDTO]:
    return [_to_library_dto(lib) for lib in service.libraries.list_libraries()]


@router.get("/{library_id}", response_model=LibraryDTO)
def get_library(
    library_id: str,
    service: VectorDBService = Depends(get_service),
) -> LibraryDTO:
    try:
        lib = service.libraries.get_library(library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )
    return _to_library_dto(lib)


@router.patch(
    "/{library_id}",
    response_model=LibraryDTO,
    dependencies=[Depends(require_api_key)],
)
def update_library(
    library_id: str,
    payload: UpdateLibraryDTO,
    service: VectorDBService = Depends(get_service),
) -> LibraryDTO:
    try:
        lib = service.libraries.update_library(
            library_id, payload.name, payload.description, payload.metadata
        )
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )
    return _to_library_dto(lib)


@router.delete(
    "/{library_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[Depends(require_api_key)],
)
def delete_library(
    library_id: str,
    service: VectorDBService = Depends(get_service),
) -> Response:
    service.libraries.delete_library_cascade(library_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{library_id}/documents",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentDTO,
    dependencies=[Depends(require_api_key)],
)
def create_document(
    library_id: str,
    payload: CreateDocumentDTO,
    service: VectorDBService = Depends(get_service),
) -> DocumentDTO:
    try:
        doc = service.documents.create_document(
            library_id, payload.title, payload.description, payload.metadata
        )
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Library not found",
        )
    return DocumentDTO(
        id=doc.id,
        library_id=doc.library_id,
        title=doc.title,
        description=doc.description,
        metadata=doc.metadata,
    )


@router.get("/{library_id}/documents", response_model=list[DocumentDTO])
def list_documents(
    library_id: str,
    service: VectorDBService = Depends(get_service),
) -> list[DocumentDTO]:
    try:
        service.libraries.get_library(library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )
    documents = service.documents.list_documents(library_id)
    return [
        DocumentDTO(
            id=doc.id,
            library_id=doc.library_id,
            title=doc.title,
            description=doc.description,
            metadata=doc.metadata,
        )
        for doc in documents
    ]


@router.get("/{library_id}/documents/{document_id}", response_model=DocumentDTO)
def get_document(
    library_id: str,
    document_id: str,
    service: VectorDBService = Depends(get_service),
) -> DocumentDTO:
    try:
        doc = service.documents.get_document(document_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {document_id}",
        )
    if doc.library_id != library_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found in library {library_id}",
        )
    return DocumentDTO(
        id=doc.id,
        library_id=doc.library_id,
        title=doc.title,
        description=doc.description,
        metadata=doc.metadata,
    )


@router.patch(
    "/{library_id}/documents/{document_id}",
    response_model=DocumentDTO,
    dependencies=[Depends(require_api_key)],
)
def update_document(
    library_id: str,
    document_id: str,
    payload: UpdateDocumentDTO,
    service: VectorDBService = Depends(get_service),
) -> DocumentDTO:
    try:
        existing = service.documents.get_document(document_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {document_id}",
        )

    if existing.library_id != library_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found in library {library_id}",
        )

    doc = service.documents.update_document(
        document_id, payload.title, payload.description, payload.metadata
    )
    return DocumentDTO(
        id=doc.id,
        library_id=doc.library_id,
        title=doc.title,
        description=doc.description,
        metadata=doc.metadata,
    )


@router.delete(
    "/{library_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[Depends(require_api_key)],
)
def delete_document(
    library_id: str,
    document_id: str,
    service: VectorDBService = Depends(get_service),
) -> Response:
    try:
        existing = service.documents.get_document(document_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {document_id}",
        )

    if existing.library_id != library_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found in library {library_id}",
        )

    service.documents.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{library_id}/chunks",
    status_code=status.HTTP_201_CREATED,
    response_model=ChunkDTO,
    dependencies=[Depends(require_api_key)],
)
def create_chunk(
    library_id: str,
    payload: CreateChunkDTO,
    service: VectorDBService = Depends(get_service),
) -> ChunkDTO:
    try:
        chunk = service.chunks.create_chunk(
            library_id,
            payload.document_id,
            payload.text,
            payload.embedding,
            payload.metadata,
        )
    except MemoryLimitExceededException as e:
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail=str(e),
        )
    except DimensionalityMismatchException as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or mismatched library",
        )
    return ChunkDTO(
        id=chunk.id,
        document_id=chunk.document_id,
        text=chunk.text,
        embedding=chunk.embedding,
        metadata=chunk.metadata,
    )


@router.get("/{library_id}/chunks", response_model=list[ChunkDTO])
def list_chunks(
    library_id: str,
    service: VectorDBService = Depends(get_service),
) -> list[ChunkDTO]:
    try:
        service.libraries.get_library(library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )
    chunks = service.chunks.list_chunks(library_id)
    return [
        ChunkDTO(
            id=chunk.id,
            document_id=chunk.document_id,
            text=chunk.text,
            embedding=chunk.embedding,
            metadata=chunk.metadata,
        )
        for chunk in chunks
    ]


@router.get("/{library_id}/chunks/{chunk_id}", response_model=ChunkDTO)
def get_chunk(
    library_id: str,
    chunk_id: str,
    service: VectorDBService = Depends(get_service),
) -> ChunkDTO:
    try:
        chunk = service.chunks.get_chunk(chunk_id)
        parent_doc = service.documents.get_document(chunk.document_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk not found: {chunk_id}",
        )
    if parent_doc.library_id != library_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk {chunk_id} not found in library {library_id}",
        )
    return ChunkDTO(
        id=chunk.id,
        document_id=chunk.document_id,
        text=chunk.text,
        embedding=chunk.embedding,
        metadata=chunk.metadata,
    )


@router.patch(
    "/{library_id}/chunks/{chunk_id}",
    response_model=ChunkDTO,
    dependencies=[Depends(require_api_key)],
)
def update_chunk(
    library_id: str,
    chunk_id: str,
    payload: UpdateChunkDTO,
    service: VectorDBService = Depends(get_service),
) -> ChunkDTO:
    try:
        existing = service.chunks.get_chunk(chunk_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk not found: {chunk_id}",
        )

    try:
        parent_doc = service.documents.get_document(existing.document_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Parent document not found for chunk {chunk_id}",
        )

    if parent_doc.library_id != library_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk {chunk_id} not found in library {library_id}",
        )

    try:
        chunk = service.chunks.update_chunk(
            chunk_id, payload.text, payload.embedding, payload.metadata
        )
    except MemoryLimitExceededException as e:
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail=str(e),
        )
    except DimensionalityMismatchException as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    return ChunkDTO(
        id=chunk.id,
        document_id=chunk.document_id,
        text=chunk.text,
        embedding=chunk.embedding,
        metadata=chunk.metadata,
    )


@router.delete(
    "/{library_id}/chunks/{chunk_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[Depends(require_api_key)],
)
def delete_chunk(
    library_id: str,
    chunk_id: str,
    service: VectorDBService = Depends(get_service),
) -> Response:
    try:
        existing = service.chunks.get_chunk(chunk_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk not found: {chunk_id}",
        )

    try:
        parent_doc = service.documents.get_document(existing.document_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Parent document not found for chunk {chunk_id}",
        )

    if parent_doc.library_id != library_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk {chunk_id} not found in library {library_id}",
        )

    service.chunks.delete_chunk(chunk_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put(
    "/{library_id}/index",
    status_code=status.HTTP_200_OK,
    response_model=IndexInfoDTO,
    dependencies=[Depends(require_api_key)],
)
def create_or_replace_index(
    library_id: str,
    payload: IndexBuildRequestDTO,
    service: VectorDBService = Depends(get_service),
) -> IndexInfoDTO:
    try:
        service.libraries.get_library(library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )
    try:
        service.indices.build_index(library_id, payload.algorithm, payload.metric)
    except (InvalidAlgorithmException, InvalidMetricException) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    service.memory.record_access(library_id)
    return _to_index_dto(service.indices.get_index_info(library_id))


@router.get(
    "/{library_id}/index",
    response_model=IndexInfoDTO,
)
def get_index(
    library_id: str,
    service: VectorDBService = Depends(get_service),
) -> IndexInfoDTO:
    try:
        service.libraries.get_library(library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )
    info = service.indices.get_index_info(library_id)
    if info["algorithm"] == "none":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No index found for library {library_id}",
        )
    return _to_index_dto(info)


@router.delete(
    "/{library_id}/index",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[Depends(require_api_key)],
)
def delete_index(
    library_id: str,
    service: VectorDBService = Depends(get_service),
) -> Response:
    service.indices.clear_index(library_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{library_id}/chunks/search", response_model=SearchResponseDTO)
def search_chunks(
    library_id: str,
    request: SearchRequestDTO,
    service: VectorDBService = Depends(get_service),
) -> SearchResponseDTO:
    try:
        service.libraries.get_library(library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {library_id}",
        )

    service.memory.record_access(library_id)

    try:
        node = service.cluster.select_node(
            routing=request.routing, min_version=request.min_version
        )
    except ReplicaUnavailableException as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )

    # If the chosen replica doesn't yet have this uncommitted library, read from primary
    serving_node = node
    if node.role != "primary" and node.repository.get_library(library_id) is None:
        serving_node = service.cluster.primary
    elif node.role != "primary" and service.indices.get_index_info(library_id).get("dirty"):
        # Uncommitted mutations exist on primary — serve fresh read from primary
        serving_node = service.cluster.primary

    t0 = time.perf_counter()
    where_dicts = [p.model_dump() for p in request.where] if request.where else None
    serving_node.index_service._get_or_rebuild_index(library_id)
    items: list[SearchResultItemDTO] = []
    try:
        with serving_node.index_service.read_lock():
            results, plan = serving_node.index_service.search_with_plan(
                library_id,
                request.vector,
                request.k,
                request.metadata_filters,
                where=where_dicts,
                filter_mode=request.filter_mode,
                use_cache=request.use_cache,
                served_by_node=serving_node.node_id,
            )
            for chunk_id, score in results:
                chunk = serving_node.repository.get_chunk(chunk_id)
                if not chunk:
                    continue
                items.append(
                    SearchResultItemDTO(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        score=score,
                        text=chunk.text,
                        metadata=chunk.metadata,
                    )
                )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    service.cluster.record_read(serving_node, elapsed_ms)

    return SearchResponseDTO(
        results=items,
        metric=plan.get("metric"),
        algorithm=plan.get("algorithm"),
        query_plan=QueryPlanDTO(**plan),
    )
