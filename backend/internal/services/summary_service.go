package services

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"memora-backend/internal/repository"
)

type SummaryResponse struct {
	Summary string   `json:"summary"`
	Bullets []string `json:"bullets"`
	Source  string   `json:"source"`
}

type SummaryService struct {
	db         *sql.DB
	apiKey     string
	model      string
	httpClient *http.Client
	// geminiBaseURL is the Generative Language API root; tests point it at a fake server.
	geminiBaseURL string
}

// geminiFallbackModels are tried, in order, after the configured model fails.
// Keep them to models Google still serves: retired names (gemini-1.5/2.0/2.5-flash)
// return 404 and turn every Gemini hiccup into a rule-based summary.
var geminiFallbackModels = []string{"gemini-3.5-flash", "gemini-flash-latest"}

// geminiRequestTimeout bounds one Gemini call. Current "thinking" Flash models
// take roughly 9-15s for a summary and occasionally longer, so 30s was too tight.
const geminiRequestTimeout = 60 * time.Second

func NewSummaryService(db *sql.DB, apiKey string, model string) *SummaryService {
	if strings.TrimSpace(model) == "" {
		model = "gemini-flash-latest"
	}
	return &SummaryService{
		db:     db,
		apiKey: strings.TrimSpace(apiKey),
		model:  strings.TrimSpace(model),
		httpClient: &http.Client{
			Timeout: geminiRequestTimeout,
		},
		geminiBaseURL: "https://generativelanguage.googleapis.com/v1beta",
	}
}

// geminiModelsToTry returns the configured model followed by the fallbacks, without duplicates.
func (s *SummaryService) geminiModelsToTry() []string {
	models := make([]string, 0, 1+len(geminiFallbackModels))
	seen := map[string]bool{}
	for _, m := range append([]string{s.model}, geminiFallbackModels...) {
		if m == "" || seen[m] {
			continue
		}
		seen[m] = true
		models = append(models, m)
	}
	return models
}

func (s *SummaryService) GenerateContentSummary(ctx context.Context, contentID string) (SummaryResponse, error) {
	if contentID == "" {
		return SummaryResponse{}, ErrValidation
	}

	var title, description, contentType, sourceURL string
	err := s.db.QueryRowContext(ctx, `
		SELECT title, description, type, COALESCE(source_url, '')
		FROM content
		WHERE id = $1
	`, contentID).Scan(&title, &description, &contentType, &sourceURL)
	if errors.Is(err, sql.ErrNoRows) {
		return SummaryResponse{}, repository.ErrNotFound
	}
	if err != nil {
		return SummaryResponse{}, err
	}

	var cleanText, rawText string
	_ = s.db.QueryRowContext(ctx, `
		SELECT COALESCE(clean_text, ''), COALESCE(raw_text, '')
		FROM ingestion_results
		WHERE content_id = $1
		ORDER BY created_at DESC
		LIMIT 1
	`, contentID).Scan(&cleanText, &rawText)

	textToSummarize := cleanText
	if textToSummarize == "" {
		textToSummarize = rawText
	}
	if textToSummarize == "" {
		textToSummarize = description
	}
	if textToSummarize == "" {
		textToSummarize = title
	}

	if len(textToSummarize) > 8000 {
		textToSummarize = textToSummarize[:8000]
	}

	// Try Gemini AI if API key is present
	if s.apiKey != "" && len(textToSummarize) > 10 {
		aiResp, aiErr := s.callGemini(ctx, title, contentType, textToSummarize)
		if aiErr == nil && len(aiResp.Bullets) > 0 {
			return aiResp, nil
		}
		slog.Warn("gemini summary call failed, falling back to rule-based summary", "err", aiErr)
	}

	// Graceful fallback: construct intelligent summary from available content
	return s.buildFallbackSummary(title, description, textToSummarize), nil
}

type geminiGenerateRequest struct {
	Contents         []geminiContent        `json:"contents"`
	GenerationConfig geminiGenerationConfig `json:"generationConfig"`
}

type geminiGenerationConfig struct {
	Temperature     float64 `json:"temperature"`
	MaxOutputTokens int     `json:"maxOutputTokens"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiPart struct {
	Text string `json:"text"`
}

type geminiGenerateResponse struct {
	Candidates []struct {
		Content      geminiContent `json:"content"`
		FinishReason string        `json:"finishReason"`
	} `json:"candidates"`
}

func (s *SummaryService) callGemini(ctx context.Context, title string, contentType string, text string) (SummaryResponse, error) {
	prompt := fmt.Sprintf(`You are Mindshelf AI, an intelligent memory and summarization engine.
Summarize the following %s content concisely.

Content Title: %s
Content Transcript/Text:
%s

Output EXACTLY in this format:
SUMMARY: <1 or 2 crisp sentences capturing the core topic and main takeaway>
TAKEAWAYS:
• <takeaway 1>
• <takeaway 2>
• <takeaway 3>
• <takeaway 4>`, contentType, title, text)

	payload := geminiGenerateRequest{
		Contents: []geminiContent{
			{Role: "user", Parts: []geminiPart{{Text: prompt}}},
		},
		GenerationConfig: geminiGenerationConfig{
			Temperature: 0.2,
			// Thinking models spend part of this budget on hidden reasoning
			// (~400-500 tokens for a short summary); 1024 risked an empty reply.
			MaxOutputTokens: 2048,
		},
	}

	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return SummaryResponse{}, err
	}

	for _, modelName := range s.geminiModelsToTry() {
		if err := ctx.Err(); err != nil {
			return SummaryResponse{}, err
		}
		started := time.Now()
		rawText, err := s.generateWithModel(ctx, modelName, bodyBytes)
		if err != nil {
			slog.Warn("gemini summary attempt failed", "model", modelName, "elapsed", time.Since(started).Round(time.Millisecond), "err", err)
			continue
		}
		return parseGeminiOutput(rawText)
	}

	return SummaryResponse{}, errors.New("all gemini model attempts failed")
}

// generateWithModel makes one generateContent call and returns the reply text.
// Every way it can fail comes back as an error so the caller can log it.
func (s *SummaryService) generateWithModel(ctx context.Context, modelName string, body []byte) (string, error) {
	endpoint := fmt.Sprintf("%s/models/%s:generateContent", s.geminiBaseURL, modelName)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", s.apiKey)

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return "", fmt.Errorf("status %d: %s", resp.StatusCode, strings.TrimSpace(string(respBody)))
	}

	var decoded geminiGenerateResponse
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		return "", fmt.Errorf("decode response: %w", err)
	}
	if len(decoded.Candidates) == 0 {
		return "", errors.New("no candidates in response")
	}

	candidate := decoded.Candidates[0]
	var text strings.Builder
	for _, part := range candidate.Content.Parts {
		text.WriteString(part.Text)
	}
	if strings.TrimSpace(text.String()) == "" {
		return "", fmt.Errorf("empty reply (finishReason=%s)", candidate.FinishReason)
	}
	return text.String(), nil
}

func parseGeminiOutput(raw string) (SummaryResponse, error) {
	lines := strings.Split(raw, "\n")
	var summaryText string
	var bullets []string
	inTakeaways := false

	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}

		if strings.HasPrefix(strings.ToUpper(trimmed), "SUMMARY:") {
			summaryText = strings.TrimSpace(trimmed[8:])
			continue
		}

		if strings.HasPrefix(strings.ToUpper(trimmed), "TAKEAWAYS:") {
			inTakeaways = true
			continue
		}

		if inTakeaways || strings.HasPrefix(trimmed, "•") || strings.HasPrefix(trimmed, "-") || strings.HasPrefix(trimmed, "*") {
			cleanBullet := strings.TrimLeft(trimmed, "•-*0123456789. ")
			if cleanBullet != "" {
				bullets = append(bullets, cleanBullet)
			}
		} else if summaryText == "" && !inTakeaways {
			summaryText = trimmed
		}
	}

	if summaryText == "" && len(bullets) > 0 {
		summaryText = bullets[0]
		bullets = bullets[1:]
	}

	return SummaryResponse{
		Summary: summaryText,
		Bullets: bullets,
		Source:  "gemini-ai",
	}, nil
}

func (s *SummaryService) buildFallbackSummary(title string, description string, text string) SummaryResponse {
	sentences := strings.Split(text, ".")
	var bullets []string

	mainSummary := description
	if mainSummary == "" && len(sentences) > 0 {
		mainSummary = strings.TrimSpace(sentences[0]) + "."
	}
	if mainSummary == "" {
		mainSummary = fmt.Sprintf("Extracted knowledge summary for %s.", title)
	}

	for _, sentence := range sentences {
		trimmed := strings.TrimSpace(sentence)
		if len(trimmed) > 20 && len(trimmed) < 200 {
			bullets = append(bullets, trimmed)
		}
		if len(bullets) >= 4 {
			break
		}
	}

	if len(bullets) == 0 {
		bullets = []string{
			fmt.Sprintf("Primary subject: %s", title),
			"Extracted content with speech transcription and visual frame OCR.",
			"Indexed in PostgreSQL and vector storage for instant semantic recall.",
		}
	}

	return SummaryResponse{
		Summary: mainSummary,
		Bullets: bullets,
		Source:  "extracted-content",
	}
}
