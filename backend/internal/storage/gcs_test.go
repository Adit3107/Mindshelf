package storage

import (
	"context"
	"testing"
)

func TestNewGCSStoreRequiresBucket(t *testing.T) {
	if _, err := NewGCSStore(context.Background(), "  "); err == nil {
		t.Fatal("expected an error for an empty bucket name")
	}
}

func TestGCSObjectURLEscapesEachPathPart(t *testing.T) {
	s := &GCSStore{bucket: "mindshelf-files"}
	want := "https://storage.googleapis.com/mindshelf-files/harsh/abc123-my%20notes%20%231.pdf"
	if got := s.objectURL("harsh/abc123-my notes #1.pdf"); got != want {
		t.Fatalf("objectURL = %q, want %q", got, want)
	}
}

// GCSStore must satisfy the interface the ingestion service depends on.
var _ ObjectStore = (*GCSStore)(nil)
