package services

import (
	"context"
	"errors"
	"testing"

	"memora-backend/internal/ingestion"
	objectstorage "memora-backend/internal/storage"
)

type recordingObjectStore struct {
	deleted   []string
	deleteErr error
}

func (s *recordingObjectStore) PutObject(context.Context, objectstorage.PutObjectInput) (objectstorage.ObjectMetadata, error) {
	return objectstorage.ObjectMetadata{}, nil
}

func (s *recordingObjectStore) GetObject(context.Context, string) (objectstorage.GetObjectOutput, error) {
	return objectstorage.GetObjectOutput{}, nil
}

func (s *recordingObjectStore) DeleteObject(_ context.Context, key string) error {
	s.deleted = append(s.deleted, key)
	return s.deleteErr
}

func TestDiscardFailedIngestionDeletesUploadedFile(t *testing.T) {
	store := &recordingObjectStore{}
	service := &IngestionService{objectStore: store}

	// A cancelled request must still clean up.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	service.discardFailedIngestion(ctx, "", &storedFileMetadata{Key: "users/harsh/docs/abc-notes.pdf"})

	if len(store.deleted) != 1 || store.deleted[0] != "users/harsh/docs/abc-notes.pdf" {
		t.Fatalf("expected the uploaded file to be deleted, got %v", store.deleted)
	}
}

func TestDiscardFailedIngestionWithoutFileDeletesNothing(t *testing.T) {
	store := &recordingObjectStore{}
	service := &IngestionService{objectStore: store}

	service.discardFailedIngestion(context.Background(), "", nil)
	service.discardFailedIngestion(context.Background(), "", &storedFileMetadata{Key: "  "})

	if len(store.deleted) != 0 {
		t.Fatalf("expected no deletes for URL ingestions, got %v", store.deleted)
	}
}

func TestDiscardFailedIngestionSurvivesStorageError(t *testing.T) {
	store := &recordingObjectStore{deleteErr: errors.New("bucket unavailable")}
	service := &IngestionService{objectStore: store}

	// Must not panic or block; the error is only logged.
	service.discardFailedIngestion(context.Background(), "", &storedFileMetadata{Key: "k"})

	if len(store.deleted) != 1 {
		t.Fatalf("expected one delete attempt, got %d", len(store.deleted))
	}
}

func TestEmbeddingRequestsUseSmallBatches(t *testing.T) {
	if ingestion.EmbeddingRequestBatchSize > ingestion.MaxEmbeddingBatchSize {
		t.Fatalf("request batch %d exceeds client maximum %d", ingestion.EmbeddingRequestBatchSize, ingestion.MaxEmbeddingBatchSize)
	}

	chunks := make([]ingestion.ContentChunk, 100)
	batches := chunkEmbeddingBatches(chunks, ingestion.EmbeddingRequestBatchSize)
	if len(batches) != 7 {
		t.Fatalf("expected 100 chunks in 7 batches of %d, got %d", ingestion.EmbeddingRequestBatchSize, len(batches))
	}
	if last := batches[len(batches)-1]; last.start != 96 || last.end != 100 {
		t.Fatalf("unexpected last batch %+v", last)
	}
}
