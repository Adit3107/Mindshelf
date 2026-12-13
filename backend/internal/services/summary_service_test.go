package services

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestGeminiModelsToTryPutsConfiguredModelFirstWithoutDuplicates(t *testing.T) {
	s := NewSummaryService(nil, "key", "gemini-3.5-flash")

	got := s.geminiModelsToTry()
	want := []string{"gemini-3.5-flash", "gemini-flash-latest"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("geminiModelsToTry() = %v, want %v", got, want)
	}
}

func TestGeminiModelsToTryNeverUsesRetiredModels(t *testing.T) {
	s := NewSummaryService(nil, "key", "")

	for _, m := range s.geminiModelsToTry() {
		for _, retired := range []string{"gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash"} {
			if m == retired {
				t.Fatalf("retired model %q is still in the list %v", m, s.geminiModelsToTry())
			}
		}
	}
}

// fakeGemini answers generateContent calls with a canned reply per model and records the call order.
func fakeGemini(t *testing.T, replies map[string]func(w http.ResponseWriter)) (*SummaryService, *[]string) {
	t.Helper()
	var mu sync.Mutex
	var called []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		model := strings.TrimSuffix(strings.TrimPrefix(r.URL.Path, "/models/"), ":generateContent")
		mu.Lock()
		called = append(called, model)
		mu.Unlock()
		if r.Header.Get("x-goog-api-key") != "test-key" {
			t.Errorf("missing api key header for %s", model)
		}
		reply, ok := replies[model]
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		reply(w)
	}))
	t.Cleanup(srv.Close)

	s := NewSummaryService(nil, "test-key", "gemini-3.8-flash")
	s.geminiBaseURL = srv.URL
	return s, &called
}

const okGeminiReply = `{"candidates":[{"finishReason":"STOP","content":{"parts":[
	{"text":"SUMMARY: Elephants have long trunks.\nTAKEAWAYS:\n"},
	{"text":"• Filmed at the zoo\n• Trunks are long\n"}]}}]}`

func TestCallGeminiFallsBackPastEmptyAndFailedReplies(t *testing.T) {
	s, called := fakeGemini(t, map[string]func(w http.ResponseWriter){
		// Configured model: thinking used the whole budget, so no text came back.
		"gemini-3.8-flash": func(w http.ResponseWriter) {
			_, _ = w.Write([]byte(`{"candidates":[{"finishReason":"MAX_TOKENS","content":{}}]}`))
		},
		"gemini-3.5-flash": func(w http.ResponseWriter) {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"message":"high demand"}}`))
		},
		"gemini-flash-latest": func(w http.ResponseWriter) { _, _ = w.Write([]byte(okGeminiReply)) },
	})

	got, err := s.callGemini(context.Background(), "Me at the zoo", "video", "elephants have long trunks")
	if err != nil {
		t.Fatalf("callGemini returned error: %v", err)
	}
	if want := []string{"gemini-3.8-flash", "gemini-3.5-flash", "gemini-flash-latest"}; !reflect.DeepEqual(*called, want) {
		t.Fatalf("models called = %v, want %v", *called, want)
	}
	if got.Summary != "Elephants have long trunks." {
		t.Fatalf("summary = %q", got.Summary)
	}
	if len(got.Bullets) != 2 {
		t.Fatalf("expected 2 bullets joined from both parts, got %v", got.Bullets)
	}
}

func TestCallGeminiReturnsErrorWhenEveryModelFails(t *testing.T) {
	s, called := fakeGemini(t, map[string]func(w http.ResponseWriter){})

	if _, err := s.callGemini(context.Background(), "t", "video", "x"); err == nil {
		t.Fatal("expected an error when every model returns 404")
	}
	if want := []string{"gemini-3.8-flash", "gemini-3.5-flash", "gemini-flash-latest"}; !reflect.DeepEqual(*called, want) {
		t.Fatalf("expected the configured model and both fallbacks to be tried, got %v", *called)
	}
}

func TestGenerateWithModelReportsEmptyReplyReason(t *testing.T) {
	s, _ := fakeGemini(t, map[string]func(w http.ResponseWriter){
		"gemini-3.8-flash": func(w http.ResponseWriter) {
			_, _ = w.Write([]byte(`{"candidates":[{"finishReason":"MAX_TOKENS","content":{"parts":[{"text":"  "}]}}]}`))
		},
	})

	_, err := s.generateWithModel(context.Background(), "gemini-3.8-flash", []byte(`{}`))
	if err == nil || !strings.Contains(err.Error(), "MAX_TOKENS") {
		t.Fatalf("expected an empty-reply error naming MAX_TOKENS, got %v", err)
	}
}
