package storage

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"strings"

	gcs "cloud.google.com/go/storage"
)

// GCSStore keeps original uploads in a Google Cloud Storage bucket.
//
// It authenticates with Application Default Credentials, so no key file is needed:
// on a GCP VM it uses the service account attached to the VM, and on a laptop it
// uses `gcloud auth application-default login`.
type GCSStore struct {
	bucket string
	client *gcs.Client
}

func NewGCSStore(ctx context.Context, bucket string) (*GCSStore, error) {
	bucket = strings.TrimSpace(bucket)
	if bucket == "" {
		return nil, errors.New("GCS_BUCKET is required")
	}

	client, err := gcs.NewClient(ctx)
	if err != nil {
		return nil, fmt.Errorf("create gcs client: %w", err)
	}

	return &GCSStore{bucket: bucket, client: client}, nil
}

func (s *GCSStore) PutObject(ctx context.Context, input PutObjectInput) (ObjectMetadata, error) {
	writer := s.client.Bucket(s.bucket).Object(input.Key).NewWriter(ctx)
	writer.ContentType = input.ContentType

	if _, err := io.Copy(writer, input.Body); err != nil {
		_ = writer.Close()
		return ObjectMetadata{}, fmt.Errorf("upload %s: %w", input.Key, err)
	}
	// The object only exists once Close succeeds.
	if err := writer.Close(); err != nil {
		return ObjectMetadata{}, fmt.Errorf("finish upload %s: %w", input.Key, err)
	}

	return ObjectMetadata{
		Bucket:      s.bucket,
		Key:         input.Key,
		URL:         s.objectURL(input.Key),
		ContentType: input.ContentType,
		Size:        writer.Attrs().Size,
	}, nil
}

func (s *GCSStore) GetObject(ctx context.Context, key string) (GetObjectOutput, error) {
	reader, err := s.client.Bucket(s.bucket).Object(key).NewReader(ctx)
	if err != nil {
		return GetObjectOutput{}, err
	}

	return GetObjectOutput{
		Body:        reader,
		ContentType: reader.Attrs.ContentType,
		Size:        reader.Attrs.Size,
	}, nil
}

func (s *GCSStore) DeleteObject(ctx context.Context, key string) error {
	err := s.client.Bucket(s.bucket).Object(key).Delete(ctx)
	if errors.Is(err, gcs.ErrObjectNotExist) {
		return nil
	}
	return err
}

// objectURL is a stable reference to the object. The bucket is private, so this
// URL only opens for callers with access; the app reads files through GetObject.
func (s *GCSStore) objectURL(key string) string {
	escapedParts := make([]string, 0)
	for _, part := range strings.Split(key, "/") {
		escapedParts = append(escapedParts, url.PathEscape(part))
	}
	return "https://storage.googleapis.com/" + url.PathEscape(s.bucket) + "/" + strings.Join(escapedParts, "/")
}
