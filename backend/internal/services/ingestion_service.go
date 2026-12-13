package services

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"strings"
	"sync"
	"time"

	"memora-backend/internal/ingestion"
	"memora-backend/internal/models"
	"memora-backend/internal/repository"
	objectstorage "memora-backend/internal/storage"
)

var ErrFileStorageNotConfigured = errors.New("file storage is not configured")

type IngestionService struct {
	contentRepo             *repository.ContentRepository
	spaceRepo               *repository.SpaceRepository
	userRepo                *repository.UserRepository
	ingestionRepo           *repository.IngestionRepository
	extractors              map[ingestion.DetectedContentType]ingestion.Extractor
	fileExtractors          map[ingestion.DetectedContentType]ingestion.Extractor
	embeddingClient         *ingestion.PythonEmbeddingClient
	embeddingDimension      int
	embeddingMaxConcurrency int
	chunkConfig             ingestion.ChunkConfig
	objectStore             objectstorage.ObjectStore
}

type IngestURLInput struct {
	UserID  string
	SpaceID string
	Name    string
	URL     string
}

type IngestFileInput struct {
	UserID      string
	SpaceID     string
	Name        string
	FileName    string
	ContentType string
	FileSize    int64
	Body        io.Reader
}

type IngestResult struct {
	ContentID   string                     `json:"content_id"`
	IngestionID string                     `json:"ingestion_id"`
	Status      repository.IngestionStatus `json:"status"`
	Title       string                     `json:"title"`
	ContentType models.ContentType         `json:"content_type"`
	ChunkCount  int                        `json:"chunk_count"`
}

type IngestURLResult = IngestResult

type IngestionDetail = repository.StoredIngestionResult

func NewIngestionService(contentRepo *repository.ContentRepository, spaceRepo *repository.SpaceRepository, userRepo *repository.UserRepository, ingestionRepo *repository.IngestionRepository, aiServiceURL string, embeddingDimension int, embeddingMaxConcurrency int, objectStore objectstorage.ObjectStore) *IngestionService {
	pythonClient := ingestion.NewPythonExtractionClient(aiServiceURL, nil)
	embeddingClient := ingestion.NewPythonEmbeddingClient(aiServiceURL, nil, embeddingDimension)
	if embeddingDimension <= 0 {
		embeddingDimension = ingestion.DefaultEmbeddingDimension
	}
	if embeddingMaxConcurrency <= 0 {
		embeddingMaxConcurrency = 1
	}

	return &IngestionService{
		contentRepo:             contentRepo,
		spaceRepo:               spaceRepo,
		userRepo:                userRepo,
		ingestionRepo:           ingestionRepo,
		embeddingClient:         embeddingClient,
		embeddingDimension:      embeddingDimension,
		embeddingMaxConcurrency: embeddingMaxConcurrency,
		objectStore:             objectStore,
		extractors: map[ingestion.DetectedContentType]ingestion.Extractor{
			ingestion.DetectedContentTypeYouTube:       ingestion.NewYouTubeExtractor(pythonClient),
			ingestion.DetectedContentTypeInstagramReel: ingestion.NewReelExtractor(pythonClient),
			ingestion.DetectedContentTypeFacebookReel:  ingestion.NewReelExtractor(pythonClient),
			ingestion.DetectedContentTypeWebArticle:    ingestion.NewWebArticleExtractor(nil),
		},
		fileExtractors: map[ingestion.DetectedContentType]ingestion.Extractor{
			ingestion.DetectedContentTypePDF:   ingestion.NewPythonDocumentExtractor(pythonClient),
			ingestion.DetectedContentTypeDOCX:  ingestion.NewPythonDocumentExtractor(pythonClient),
			ingestion.DetectedContentTypePPTX:  ingestion.NewPythonDocumentExtractor(pythonClient),
			ingestion.DetectedContentTypeTXT:   ingestion.NewDocumentExtractor(),
			ingestion.DetectedContentTypeCSV:   ingestion.NewDocumentExtractor(),
			ingestion.DetectedContentTypeXLSX:  ingestion.NewDocumentExtractor(),
			ingestion.DetectedContentTypeImage: ingestion.NewPythonImageExtractor(pythonClient),
		},
		chunkConfig: ingestion.DefaultChunkConfig(),
	}
}

func (s *IngestionService) IngestURL(ctx context.Context, input IngestURLInput) (IngestURLResult, error) {
	userID := strings.TrimSpace(input.UserID)
	spaceID := strings.TrimSpace(input.SpaceID)
	sourceURL := ingestion.NormalizeSourceURL(input.URL)
	if userID == "" || spaceID == "" || sourceURL == "" {
		return IngestURLResult{}, ErrValidation
	}

	detected, err := ingestion.DetectURL(sourceURL)
	if err != nil {
		return IngestURLResult{}, err
	}

	extractor, ok := s.extractors[detected]
	if !ok {
		return IngestURLResult{}, ingestion.ErrUnsupportedSourceType
	}

	inputName := strings.TrimSpace(input.Name)
	return s.runIngestion(ctx, runIngestionInput{
		userID:      userID,
		spaceID:     spaceID,
		title:       fallbackTitle(sourceURL),
		name:        displayTitle(inputName, contentDisplayName(fallbackTitle(sourceURL), modelContentTypeForDetected(detected), &sourceURL)),
		lockName:    inputName != "",
		contentType: modelContentTypeForDetected(detected),
		sourceURL:   &sourceURL,
		extractor:   extractor,
		extractInput: ingestion.ExtractInput{
			SourceURL: sourceURL,
		},
	})
}

func (s *IngestionService) GetIngestionResult(ctx context.Context, ingestionID string) (IngestionDetail, error) {
	ingestionID = strings.TrimSpace(ingestionID)
	if ingestionID == "" {
		return IngestionDetail{}, ErrValidation
	}
	return s.ingestionRepo.GetByID(ctx, ingestionID)
}

func (s *IngestionService) IngestFile(ctx context.Context, input IngestFileInput) (IngestResult, error) {
	userID := strings.TrimSpace(input.UserID)
	spaceID := strings.TrimSpace(input.SpaceID)
	fileName := strings.TrimSpace(input.FileName)
	contentType := strings.TrimSpace(input.ContentType)
	if userID == "" || spaceID == "" || fileName == "" || input.Body == nil {
		return IngestResult{}, ErrValidation
	}

	detected, err := ingestion.DetectFile(fileName, contentType)
	if err != nil {
		return IngestResult{}, err
	}

	extractor, ok := s.fileExtractors[detected]
	if !ok {
		return IngestResult{}, ingestion.ErrUnsupportedSourceType
	}
	if err := s.validateSpace(userID, spaceID); err != nil {
		return IngestResult{}, err
	}
	if s.objectStore == nil {
		return IngestResult{}, ErrFileStorageNotConfigured
	}

	fileBytes, err := io.ReadAll(input.Body)
	if err != nil {
		return IngestResult{}, err
	}
	fileSize := int64(len(fileBytes))
	storedFile, err := s.storeUploadedFile(ctx, userID, s.storageOwnerName(userID), fileName, contentType, fileSize, fileBytes)
	if err != nil {
		return IngestResult{}, err
	}

	inputName := strings.TrimSpace(input.Name)
	return s.runIngestion(ctx, runIngestionInput{
		userID:      userID,
		spaceID:     spaceID,
		title:       fileName,
		name:        displayTitle(inputName, fileName),
		lockName:    inputName != "",
		contentType: modelContentTypeForDetected(detected),
		storedFile:  storedFile,
		extractor:   extractor,
		extractInput: ingestion.ExtractInput{
			FileName:    fileName,
			ContentType: contentType,
			Body:        bytes.NewReader(fileBytes),
		},
	})
}

type storedFileMetadata struct {
	Bucket       string
	Key          string
	URL          string
	OriginalName string
	ContentType  string
	Size         int64
}

func (s *IngestionService) storeUploadedFile(ctx context.Context, userID string, ownerName string, fileName string, contentType string, fileSize int64, fileBytes []byte) (*storedFileMetadata, error) {
	key, err := objectstorage.NewObjectKey(ownerName, fileName)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(contentType) == "" {
		contentType = "application/octet-stream"
	}

	meta, err := s.objectStore.PutObject(ctx, objectstorage.PutObjectInput{
		Key:         key,
		Body:        bytes.NewReader(fileBytes),
		ContentType: contentType,
		Size:        fileSize,
	})
	if err != nil {
		return nil, err
	}

	return &storedFileMetadata{
		Bucket:       meta.Bucket,
		Key:          meta.Key,
		URL:          meta.URL,
		OriginalName: fileName,
		ContentType:  meta.ContentType,
		Size:         meta.Size,
	}, nil
}

func (s *IngestionService) storageOwnerName(userID string) string {
	if s.userRepo == nil {
		return userID
	}

	user, err := s.userRepo.GetByID(userID)
	if err != nil || strings.TrimSpace(user.Name) == "" {
		return userID
	}

	return user.Name
}

func modelContentTypeForDetected(detected ingestion.DetectedContentType) models.ContentType {
	switch detected {
	case ingestion.DetectedContentTypeYouTube, ingestion.DetectedContentTypeInstagramReel, ingestion.DetectedContentTypeFacebookReel:
		return models.ContentTypeVideo
	case ingestion.DetectedContentTypeImage:
		return models.ContentTypeImage
	case ingestion.DetectedContentTypeWebArticle:
		return models.ContentTypeArticle
	default:
		return models.ContentTypeDocument
	}
}

func fallbackTitle(sourceURL string) string {
	if sourceURL == "" {
		return "Untitled"
	}
	return sourceURL
}

func displayTitle(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return strings.TrimSpace(value)
		}
	}
	return "Untitled"
}

func IsIngestionClientError(err error) bool {
	return errors.Is(err, ingestion.ErrInvalidURL) ||
		errors.Is(err, ingestion.ErrUnsupportedSourceType) ||
		errors.Is(err, ingestion.ErrUnexpectedContentType) ||
		errors.Is(err, ingestion.ErrEmptyContent) ||
		errors.Is(err, ingestion.ErrInaccessibleSource) ||
		errors.Is(err, ingestion.ErrExtractionFailed) ||
		errors.Is(err, ingestion.ErrTranscriptUnavailable) ||
		errors.Is(err, ingestion.ErrYouTubeCaptionsRequired) ||
		errors.Is(err, ingestion.ErrVideoTooLong) ||
		errors.Is(err, ingestion.ErrEmbeddingFailed)
}

type runIngestionInput struct {
	userID       string
	spaceID      string
	name         string
	lockName     bool
	title        string
	contentType  models.ContentType
	sourceURL    *string
	storedFile   *storedFileMetadata
	extractor    ingestion.Extractor
	extractInput ingestion.ExtractInput
}

func (s *IngestionService) runIngestion(ctx context.Context, input runIngestionInput) (IngestResult, error) {
	if err := s.validateSpace(input.userID, input.spaceID); err != nil {
		return IngestResult{}, err
	}

	now := time.Now().UTC()
	contentToCreate := models.Content{
		UserID:      input.userID,
		SpaceID:     input.spaceID,
		Name:        displayTitle(input.name, input.title),
		Title:       input.title,
		Description: "",
		Type:        input.contentType,
		SourceURL:   input.sourceURL,
		CreatedAt:   now,
		UpdatedAt:   now,
	}
	applyStoredFileMetadata(&contentToCreate, input.storedFile)

	content, err := s.contentRepo.Create(contentToCreate)
	if err != nil {
		s.discardFailedIngestion(ctx, "", input.storedFile)
		return IngestResult{}, err
	}

	ingestionID, err := s.ingestionRepo.CreatePending(ctx, content.ID)
	if err != nil {
		s.discardFailedIngestion(ctx, content.ID, input.storedFile)
		return IngestResult{}, err
	}
	if err := s.ingestionRepo.MarkProcessing(ctx, ingestionID); err != nil {
		s.discardFailedIngestion(ctx, content.ID, input.storedFile)
		return IngestResult{}, err
	}
	slog.Info("ingestion processing", "content_id", content.ID, "ingestion_id", ingestionID, "content_type", input.contentType)
	markFailed := func(stage string, cause error) {
		slog.Error("ingestion failed", "ingestion_id", ingestionID, "content_id", content.ID, "stage", stage, "error", cause.Error())
		// The caller gets the error in the response, so keep nothing behind: a
		// failed item would otherwise sit in the user's library with no text.
		s.discardFailedIngestion(ctx, content.ID, input.storedFile)
	}

	extracted, err := input.extractor.Extract(ctx, input.extractInput)
	if err != nil {
		markFailed("extraction", err)
		return IngestResult{}, err
	}

	cleaned, err := ingestion.CleanIngestionResult(extracted)
	if err != nil {
		markFailed("cleaning", err)
		return IngestResult{}, err
	}

	content = contentWithExtractedMetadata(content, cleaned, input.lockName)
	if updatedContent, err := s.contentRepo.Update(content.ID, content); err != nil {
		markFailed("content_metadata", err)
		return IngestResult{}, err
	} else {
		content = updatedContent
	}

	chunks, err := ingestion.ChunkIngestionResult(cleaned, s.chunkConfig)
	if err != nil {
		markFailed("chunking", err)
		return IngestResult{}, err
	}

	if err := s.embedChunks(ctx, chunks); err != nil {
		markFailed("embedding", err)
		return IngestResult{}, err
	}

	if err := s.ingestionRepo.SaveCompleted(ctx, ingestionID, content.ID, cleaned, chunks); err != nil {
		markFailed("persistence", err)
		return IngestResult{}, err
	}

	slog.Info("ingestion completed", "content_id", content.ID, "ingestion_id", ingestionID, "chunk_count", len(chunks))
	return IngestResult{
		ContentID:   content.ID,
		IngestionID: ingestionID,
		Status:      repository.IngestionStatusCompleted,
		Title:       displayTitle(content.Name, cleaned.Title, content.Title),
		ContentType: input.contentType,
		ChunkCount:  len(chunks),
	}, nil
}

// discardFailedIngestion removes what a failed ingestion created: the content
// row (its ingestion records and chunks cascade with it) and the uploaded file.
// Cleanup errors are logged, not returned, so the caller still reports the
// original failure.
func (s *IngestionService) discardFailedIngestion(ctx context.Context, contentID string, storedFile *storedFileMetadata) {
	// Run even if the request was cancelled, with its own short deadline.
	cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()

	if contentID != "" && s.contentRepo != nil {
		if err := s.contentRepo.Delete(contentID); err != nil && !errors.Is(err, repository.ErrNotFound) {
			slog.Error("failed ingestion content could not be removed", "content_id", contentID, "error", err)
		}
	}
	if storedFile != nil && strings.TrimSpace(storedFile.Key) != "" && s.objectStore != nil {
		if err := s.objectStore.DeleteObject(cleanupCtx, storedFile.Key); err != nil {
			slog.Error("failed ingestion file could not be removed", "key", storedFile.Key, "error", err)
		}
	}
}

func applyStoredFileMetadata(content *models.Content, storedFile *storedFileMetadata) {
	if storedFile == nil {
		return
	}
	if strings.TrimSpace(storedFile.Bucket) != "" {
		content.StorageBucket = &storedFile.Bucket
	}
	if strings.TrimSpace(storedFile.Key) != "" {
		content.StorageKey = &storedFile.Key
	}
	if strings.TrimSpace(storedFile.URL) != "" {
		content.SourceURL = &storedFile.URL
	}
	if strings.TrimSpace(storedFile.OriginalName) != "" {
		content.OriginalFilename = &storedFile.OriginalName
	}
	if strings.TrimSpace(storedFile.ContentType) != "" {
		content.FileContentType = &storedFile.ContentType
	}
	if storedFile.Size >= 0 {
		content.FileSize = &storedFile.Size
	}
}

func contentWithExtractedMetadata(content models.Content, cleaned ingestion.IngestionResult, lockName bool) models.Content {
	extractedTitle := strings.TrimSpace(cleaned.Title)
	if extractedTitle != "" && !looksLikeURL(extractedTitle) {
		content.Title = extractedTitle
		if !lockName {
			content.Name = extractedTitle
		}
	} else if strings.TrimSpace(content.Name) == "" {
		content.Name = contentDisplayName(content.Title, content.Type, content.SourceURL)
	}

	if description := strings.TrimSpace(cleaned.Description); description != "" {
		content.Description = description
	}
	if thumb, ok := cleaned.Metadata["thumbnail_url"]; ok && strings.TrimSpace(thumb) != "" && (content.ThumbnailURL == nil || *content.ThumbnailURL == "") {
		trimmed := strings.TrimSpace(thumb)
		content.ThumbnailURL = &trimmed
	}
	content.UpdatedAt = time.Now().UTC()
	return content
}

func (s *IngestionService) validateSpace(userID string, spaceID string) error {
	space, err := s.spaceRepo.GetByID(spaceID)
	if err != nil {
		return err
	}
	if space.UserID != userID {
		return repository.ErrNotFound
	}

	return nil
}

func (s *IngestionService) embedChunks(ctx context.Context, chunks []ingestion.ContentChunk) error {
	if s.embeddingClient == nil {
		return ingestion.ErrEmbeddingFailed
	}

	batches := chunkEmbeddingBatches(chunks, ingestion.EmbeddingRequestBatchSize)
	if len(batches) == 0 {
		return ingestion.ErrEmptyContent
	}
	if s.embeddingMaxConcurrency <= 1 || len(batches) == 1 {
		return s.embedChunkBatchesSequential(ctx, chunks, batches)
	}

	return s.embedChunkBatchesConcurrent(ctx, chunks, batches)
}

type embeddingBatchRange struct {
	start int
	end   int
}

func chunkEmbeddingBatches(chunks []ingestion.ContentChunk, batchSize int) []embeddingBatchRange {
	if batchSize <= 0 {
		batchSize = ingestion.MaxEmbeddingBatchSize
	}

	batches := make([]embeddingBatchRange, 0, (len(chunks)+batchSize-1)/batchSize)
	for start := 0; start < len(chunks); start += batchSize {
		end := start + batchSize
		if end > len(chunks) {
			end = len(chunks)
		}
		batches = append(batches, embeddingBatchRange{start: start, end: end})
	}
	return batches
}

func (s *IngestionService) embedChunkBatchesSequential(ctx context.Context, chunks []ingestion.ContentChunk, batches []embeddingBatchRange) error {
	for _, batchRange := range batches {
		if err := s.embedChunkBatch(ctx, chunks, batchRange); err != nil {
			return err
		}
	}
	return nil
}

func (s *IngestionService) embedChunkBatchesConcurrent(ctx context.Context, chunks []ingestion.ContentChunk, batches []embeddingBatchRange) error {
	workerCount := s.embeddingMaxConcurrency
	if workerCount > len(batches) {
		workerCount = len(batches)
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	jobs := make(chan embeddingBatchRange)
	errs := make(chan error, 1)
	var wg sync.WaitGroup

	for worker := 0; worker < workerCount; worker++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for batchRange := range jobs {
				if err := s.embedChunkBatch(ctx, chunks, batchRange); err != nil {
					select {
					case errs <- err:
						cancel()
					default:
					}
					return
				}
			}
		}()
	}

dispatch:
	for _, batchRange := range batches {
		select {
		case <-ctx.Done():
			break dispatch
		case jobs <- batchRange:
		}
	}
	close(jobs)
	wg.Wait()

	select {
	case err := <-errs:
		return err
	default:
		return ctx.Err()
	}
}

func (s *IngestionService) embedChunkBatch(ctx context.Context, chunks []ingestion.ContentChunk, batchRange embeddingBatchRange) error {
	texts := make([]string, 0, batchRange.end-batchRange.start)
	for index := batchRange.start; index < batchRange.end; index++ {
		texts = append(texts, chunks[index].Text)
	}

	batch, err := s.embeddingClient.GenerateDocuments(ctx, texts)
	if err != nil {
		return err
	}
	for index, embedding := range batch.Embeddings {
		chunks[batchRange.start+index].Embedding = embedding
		chunks[batchRange.start+index].EmbeddingModel = batch.Model
	}

	return nil
}

// Why this file exists:
// The service coordinates the ingestion workflow: create content, mark status,
// extract, clean, chunk, persist, and report the result.
// It is the orchestration layer between HTTP handlers, extractors, and repositories.
