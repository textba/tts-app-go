package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"html/template"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"

	"github.com/google/uuid"
	"github.com/joho/godotenv"
	"golang.org/x/image/font"
	"golang.org/x/image/font/basicfont"
	"golang.org/x/image/math/fixed"
)

var (
	baseDir     string
	audioDir    string
	historyFile string
	templates   *template.Template
	openAIKey   string
	inworldKey  string
	historyMu   sync.Mutex
)

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type Voice struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}

type PageData struct {
	ELVoices   []Voice
	HasOpenAI  bool
	HasInworld bool
}

type HistoryItem struct {
	ID          string `json:"id"`
	Question    string `json:"question"`
	Answer      string `json:"answer"`
	TargetChars int    `json:"target_chars,omitempty"`
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

func main() {
	_ = godotenv.Load()

	openAIKey = os.Getenv("OPENAI_API_KEY")
	inworldKey = os.Getenv("INWORLD_API_KEY")

	baseDir, _ = os.Getwd()
	audioDir = filepath.Join(baseDir, "static", "audio")
	os.MkdirAll(audioDir, 0o755)
	historyFile = filepath.Join(baseDir, "question_history.json")

	templates = template.Must(template.ParseGlob(filepath.Join(baseDir, "templates", "*.html")))

	http.HandleFunc("/", handleIndex)
	http.HandleFunc("/synthesize", handleSynthesize)
	http.HandleFunc("/ocr", handleOCR)
	http.HandleFunc("/ask-ai", handleAskAI)
	http.HandleFunc("/history", handleHistory)
	http.HandleFunc("/history/", handleHistoryDelete)
	http.HandleFunc("/code-walkthrough", handleCodeWalkthrough)
	http.Handle("/static/", http.StripPrefix("/static/", http.FileServer(http.Dir(filepath.Join(baseDir, "static")))))

	log.Println("Listening on http://localhost:5003")
	log.Fatal(http.ListenAndServe(":5003", nil))
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func getEnv(key string) string { return os.Getenv(key) }

func jsonError(w http.ResponseWriter, msg string, code int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

func jsonOK(w http.ResponseWriter, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

func getResolution(orientation, resolution string) (int, int) {
	type key struct{ o, r string }
	m := map[key][2]int{
		{"landscape", "720p"}:  {1280, 720},
		{"landscape", "1080p"}: {1920, 1080},
		{"portrait", "720p"}:   {720, 1280},
		{"portrait", "1080p"}:  {1080, 1920},
	}
	if v, ok := m[key{orientation, resolution}]; ok {
		return v[0], v[1]
	}
	return 1080, 1920
}

func getAudioDuration(path string) (float64, error) {
	out, err := exec.Command(
		"ffprobe", "-v", "error",
		"-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1",
		path,
	).Output()
	if err != nil {
		return 0, err
	}
	return strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
}

// splitSentences splits text at sentence boundaries.
func splitSentences(text string) []string {
	re := regexp.MustCompile(`(?<=[.!?])\s+`)
	parts := re.Split(strings.TrimSpace(text), -1)
	var result []string
	for _, s := range parts {
		s = strings.TrimSpace(s)
		if s != "" {
			result = append(result, s)
		}
	}
	return result
}

// chunkText splits text into chunks of roughly maxLen characters at sentence boundaries.
func chunkText(text string, maxLen int) []string {
	sentences := splitSentences(text)
	var chunks []string
	current := ""
	for _, s := range sentences {
		if len(current)+len(s) > maxLen && current != "" {
			chunks = append(chunks, strings.TrimSpace(current))
			current = s + " "
		} else {
			current += s + " "
		}
	}
	if t := strings.TrimSpace(current); t != "" {
		chunks = append(chunks, t)
	}
	if len(chunks) == 0 {
		chunks = []string{text}
	}
	return chunks
}

// ---------------------------------------------------------------------------
// Voice list from Inworld
// ---------------------------------------------------------------------------

func listVoicesFromInworld() []Voice {
	if inworldKey == "" {
		return []Voice{{ID: "Cedric", Name: "Cedric"}}
	}
	req, _ := http.NewRequest("GET", "https://api.inworld.ai/tts/v1/voices", nil)
	req.Header.Set("Authorization", "Basic "+inworldKey)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		log.Println("Inworld voices error:", err)
		return []Voice{{ID: "Cedric", Name: "Cedric"}}
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return []Voice{{ID: "Cedric", Name: "Cedric"}}
	}
	var data struct {
		Voices []struct {
			VoiceID     string `json:"voiceId"`
			DisplayName string `json:"displayName"`
		} `json:"voices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&data); err != nil {
		return []Voice{{ID: "Cedric", Name: "Cedric"}}
	}
	var voices []Voice
	for _, v := range data.Voices {
		if v.VoiceID != "" && !strings.HasPrefix(v.VoiceID, "default-") {
			name := v.DisplayName
			if name == "" {
				name = v.VoiceID
			}
			voices = append(voices, Voice{ID: v.VoiceID, Name: name})
		}
	}
	// Sort: Cedric first, then alphabetical
	sortVoices(voices)
	return voices
}

func sortVoices(voices []Voice) {
	// Simple insertion sort - voice list is small
	for i := 1; i < len(voices); i++ {
		for j := i; j > 0; j-- {
			less := false
			if voices[j].ID == "Cedric" && voices[j-1].ID != "Cedric" {
				less = true
			} else if voices[j-1].ID == "Cedric" {
				less = false
			} else {
				less = voices[j].Name < voices[j-1].Name
			}
			if less {
				voices[j], voices[j-1] = voices[j-1], voices[j]
			} else {
				break
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Inworld TTS
// ---------------------------------------------------------------------------

func inworldTTS(text, voiceID string) ([]byte, error) {
	body, _ := json.Marshal(map[string]string{
		"text":    text,
		"voiceId": voiceID,
		"modelId": "inworld-tts-1.5-max",
	})
	req, _ := http.NewRequest("POST", "https://api.inworld.ai/tts/v1/voice", bytes.NewReader(body))
	req.Header.Set("Authorization", "Basic "+inworldKey)
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("inworld request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		respBody, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("inworld TTS error %d: %s", resp.StatusCode, string(respBody))
	}
	var result struct {
		AudioContent string `json:"audioContent"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, fmt.Errorf("failed to parse inworld response: %w", err)
	}
	return base64.StdEncoding.DecodeString(result.AudioContent)
}

// generateTTSAudio generates MP3+WAV using Inworld TTS with chunking for long text.
// Returns (mp3Path, wavPath, error).
func generateTTSAudio(text, voiceID, baseName string) (string, string, error) {
	mp3Path := filepath.Join(audioDir, baseName+".mp3")
	wavPath := filepath.Join(audioDir, baseName+".wav")

	chunks := chunkText(text, 1000)
	var chunkFiles []string

	for i, chunk := range chunks {
		audioData, err := inworldTTS(chunk, voiceID)
		if err != nil {
			return "", "", err
		}
		chunkPath := filepath.Join(audioDir, fmt.Sprintf("%s_chunk%d.mp3", baseName, i))
		if err := os.WriteFile(chunkPath, audioData, 0o644); err != nil {
			return "", "", err
		}
		chunkFiles = append(chunkFiles, chunkPath)
	}

	if len(chunkFiles) == 1 {
		os.Rename(chunkFiles[0], mp3Path)
	} else {
		concatPath := filepath.Join(audioDir, baseName+"_concat.txt")
		var buf strings.Builder
		for _, cf := range chunkFiles {
			buf.WriteString(fmt.Sprintf("file '%s'\n", cf))
		}
		os.WriteFile(concatPath, []byte(buf.String()), 0o644)
		out, err := exec.Command("ffmpeg", "-y", "-f", "concat", "-safe", "0",
			"-i", concatPath, "-c", "copy", mp3Path).CombinedOutput()
		os.Remove(concatPath)
		for _, cf := range chunkFiles {
			os.Remove(cf)
		}
		if err != nil {
			return "", "", fmt.Errorf("ffmpeg concat error: %s", string(out))
		}
	}

	// Convert to WAV
	out, err := exec.Command("ffmpeg", "-y", "-i", mp3Path, wavPath).CombinedOutput()
	if err != nil {
		return "", "", fmt.Errorf("ffmpeg wav error: %s", string(out))
	}

	return mp3Path, wavPath, nil
}

// ---------------------------------------------------------------------------
// History
// ---------------------------------------------------------------------------

func loadHistory() []HistoryItem {
	historyMu.Lock()
	defer historyMu.Unlock()
	data, err := os.ReadFile(historyFile)
	if err != nil {
		return nil
	}
	var items []HistoryItem
	json.Unmarshal(data, &items)
	return items
}

func saveHistory(items []HistoryItem) {
	historyMu.Lock()
	defer historyMu.Unlock()
	data, _ := json.MarshalIndent(items, "", "  ")
	os.WriteFile(historyFile, data, 0o644)
}

// ---------------------------------------------------------------------------
// Image rendering
// ---------------------------------------------------------------------------

func getFontFace() font.Face {
	return basicfont.Face7x13
}

func wrapText(text string, maxChars int) string {
	words := strings.Fields(text)
	if len(words) == 0 {
		return ""
	}
	var lines []string
	cur := words[0]
	for _, w := range words[1:] {
		if len(cur)+1+len(w) <= maxChars {
			cur += " " + w
		} else {
			lines = append(lines, cur)
			cur = w
		}
	}
	lines = append(lines, cur)
	return strings.Join(lines, "\n")
}

func fillRect(img *image.RGBA, r image.Rectangle, c color.Color) {
	draw.Draw(img, r, image.NewUniform(c), image.Point{}, draw.Src)
}

// renderHighlightedFrames renders one PNG per sentence with the active sentence
// highlighted in yellow and others in gray. Viewport scrolls to keep active
// sentence in the upper third. Returns list of (imagePath, duration).
func renderHighlightedFrames(text string, outW, outH int, audioDur float64, baseName string) ([][2]string, error) {
	bgColor := color.RGBA{15, 23, 42, 255}
	normalColor := color.RGBA{100, 116, 139, 255} // #64748B
	highlightColor := color.RGBA{253, 224, 71, 255} // #FDE047

	face := getFontFace()
	charW := 7
	lineH := 16
	padding := int(float64(outW) * 0.08)
	maxChars := (outW - 2*padding) / charW
	if maxChars < 10 {
		maxChars = 10
	}
	lineSpacing := 8

	sentences := splitSentences(text)
	if len(sentences) == 0 {
		sentences = []string{text}
	}

	// Wrap each sentence
	wrappedSentences := make([]string, len(sentences))
	for i, s := range sentences {
		wrappedSentences[i] = wrapText(s, maxChars)
	}

	// Measure Y positions
	sentenceTops := make([]int, len(sentences))
	sentenceBottoms := make([]int, len(sentences))
	y := padding
	for i, ws := range wrappedSentences {
		sentenceTops[i] = y
		numLines := strings.Count(ws, "\n") + 1
		bottom := y + numLines*lineH
		sentenceBottoms[i] = bottom
		y = bottom + lineSpacing
	}
	totalTextH := y
	canvasH := totalTextH + outH

	// Calculate proportional duration per sentence
	totalChars := 0
	for _, s := range sentences {
		totalChars += len(s)
	}
	if totalChars == 0 {
		totalChars = 1
	}

	var frames [][2]string // [imagePath, duration]

	for activeIdx := range sentences {
		dur := (float64(len(sentences[activeIdx])) / float64(totalChars)) * audioDur

		// Draw full canvas
		canvas := image.NewRGBA(image.Rect(0, 0, outW, canvasH))
		fillRect(canvas, canvas.Bounds(), bgColor)

		for i, ws := range wrappedSentences {
			clr := normalColor
			if i == activeIdx {
				clr = highlightColor
			}
			d := &font.Drawer{
				Dst:  canvas,
				Src:  image.NewUniform(clr),
				Face: face,
			}
			for lineIdx, line := range strings.Split(ws, "\n") {
				d.Dot = fixed.P(padding, sentenceTops[i]+lineIdx*lineH+lineH)
				d.DrawString(line)
			}
		}

		// Scroll: active sentence in upper third
		cropTop := sentenceTops[activeIdx] - outH/3
		if cropTop < 0 {
			cropTop = 0
		}
		if cropTop > canvasH-outH {
			cropTop = canvasH - outH
		}

		// Crop viewport
		frame := image.NewRGBA(image.Rect(0, 0, outW, outH))
		draw.Draw(frame, frame.Bounds(), canvas, image.Point{0, cropTop}, draw.Src)

		framePath := filepath.Join(audioDir, fmt.Sprintf("%s_frame_%d.png", baseName, activeIdx))
		f, err := os.Create(framePath)
		if err != nil {
			return nil, err
		}
		png.Encode(f, frame)
		f.Close()

		frames = append(frames, [2]string{framePath, fmt.Sprintf("%.4f", dur)})
	}

	return frames, nil
}

// makeVideoFromFrames creates a video from frame images using ffmpeg concat demuxer.
func makeVideoFromFrames(frames [][2]string, audioPath, videoPath string) error {
	concatPath := videoPath + "_concat.txt"
	var buf strings.Builder
	for _, fr := range frames {
		buf.WriteString(fmt.Sprintf("file '%s'\nduration %s\n", fr[0], fr[1]))
	}
	// Repeat last frame
	buf.WriteString(fmt.Sprintf("file '%s'\n", frames[len(frames)-1][0]))
	os.WriteFile(concatPath, []byte(buf.String()), 0o644)

	out, err := exec.Command("ffmpeg", "-y",
		"-f", "concat", "-safe", "0", "-i", concatPath,
		"-i", audioPath,
		"-c:v", "libx264", "-preset", "fast", "-crf", "23",
		"-c:a", "aac", "-b:a", "128k",
		"-pix_fmt", "yuv420p",
		"-shortest", videoPath,
	).CombinedOutput()

	// Cleanup
	os.Remove(concatPath)
	for _, fr := range frames {
		os.Remove(fr[0])
	}

	if err != nil {
		return fmt.Errorf("ffmpeg error: %s", string(out))
	}
	return nil
}

// renderCodeImage renders syntax-highlighted code onto a dark background image.
// Uses a simple keyword-based colorizer since Go doesn't have Pygments.
func renderCodeImage(code string, outW, viewportH int, savePath string) (int, int, error) {
	bgColor := color.RGBA{30, 30, 46, 255}
	face := getFontFace()
	charW := 7
	lineH := 16
	paddingX := int(float64(outW) * 0.015)
	paddingY := int(float64(outW) * 0.02)

	lines := strings.Split(code, "\n")
	totalLines := len(lines)
	textH := totalLines*lineH + paddingY*2
	imgH := max(viewportH, textH+viewportH)

	// Line number gutter
	lnDigits := len(strconv.Itoa(totalLines))
	gutterW := paddingX + (lnDigits * charW) + int(float64(charW)*0.8)

	// Max chars that fit
	codeAreaW := outW - gutterW - paddingX
	maxCodeChars := max(40, codeAreaW/charW)

	// Wrap long lines
	type wrappedLine struct {
		text         string
		isContinuation bool
	}
	var wrapped []wrappedLine
	for _, line := range lines {
		if len(line) <= maxCodeChars {
			wrapped = append(wrapped, wrappedLine{text: line})
		} else {
			first := true
			for len(line) > 0 {
				end := maxCodeChars
				if end > len(line) {
					end = len(line)
				}
				chunk := line[:end]
				if first {
					wrapped = append(wrapped, wrappedLine{text: chunk})
					first = false
				} else {
					wrapped = append(wrapped, wrappedLine{text: "  " + chunk, isContinuation: true})
				}
				line = line[end:]
			}
		}
	}

	// Recalculate with wrapped lines
	totalVisual := len(wrapped)
	textH = totalVisual*lineH + paddingY*2
	imgH = max(viewportH, textH+viewportH)

	img := image.NewRGBA(image.Rect(0, 0, outW, imgH))
	fillRect(img, img.Bounds(), bgColor)

	lineNumColor := color.RGBA{100, 100, 120, 255}
	defaultColor := color.RGBA{248, 248, 242, 255}

	// Go keyword colors
	keywordColor := color.RGBA{249, 38, 114, 255}
	stringColor := color.RGBA{230, 219, 116, 255}
	commentColor := color.RGBA{117, 113, 94, 255}
	funcColor := color.RGBA{166, 226, 46, 255}
	typeColor := color.RGBA{102, 217, 239, 255}
	numberColor := color.RGBA{174, 129, 255, 255}

	goKeywords := map[string]bool{
		"package": true, "import": true, "func": true, "var": true, "const": true,
		"type": true, "struct": true, "interface": true, "map": true, "chan": true,
		"go": true, "defer": true, "return": true, "if": true, "else": true,
		"for": true, "range": true, "switch": true, "case": true, "default": true,
		"select": true, "break": true, "continue": true, "fallthrough": true,
		"nil": true, "true": true, "false": true,
	}
	goTypes := map[string]bool{
		"string": true, "int": true, "int64": true, "float64": true, "bool": true,
		"byte": true, "error": true, "uint": true, "uint8": true, "rune": true,
	}

	y := paddingY
	srcLine := 0
	for _, wl := range wrapped {
		if !wl.isContinuation {
			srcLine++
			lnStr := fmt.Sprintf("%*d", lnDigits, srcLine)
			d := &font.Drawer{Dst: img, Src: image.NewUniform(lineNumColor), Face: face}
			d.Dot = fixed.P(paddingX, y+lineH)
			d.DrawString(lnStr)
		}

		// Simple syntax coloring
		x := gutterW
		line := wl.text
		i := 0
		for i < len(line) {
			// Skip spaces
			if line[i] == ' ' || line[i] == '\t' {
				d := &font.Drawer{Dst: img, Src: image.NewUniform(defaultColor), Face: face}
				d.Dot = fixed.P(x, y+lineH)
				d.DrawString(string(line[i]))
				x += charW
				i++
				continue
			}

			// Comments
			if i < len(line)-1 && line[i] == '/' && line[i+1] == '/' {
				rest := line[i:]
				d := &font.Drawer{Dst: img, Src: image.NewUniform(commentColor), Face: face}
				d.Dot = fixed.P(x, y+lineH)
				d.DrawString(rest)
				x += len(rest) * charW
				i = len(line)
				continue
			}

			// Strings
			if line[i] == '"' || line[i] == '`' || line[i] == '\'' {
				quote := line[i]
				j := i + 1
				for j < len(line) {
					if line[j] == '\\' && quote != '`' {
						j += 2
						continue
					}
					if line[j] == quote {
						j++
						break
					}
					j++
				}
				token := line[i:j]
				d := &font.Drawer{Dst: img, Src: image.NewUniform(stringColor), Face: face}
				d.Dot = fixed.P(x, y+lineH)
				d.DrawString(token)
				x += len(token) * charW
				i = j
				continue
			}

			// Numbers
			if line[i] >= '0' && line[i] <= '9' {
				j := i
				for j < len(line) && ((line[j] >= '0' && line[j] <= '9') || line[j] == '.' || line[j] == 'x' || line[j] == 'o') {
					j++
				}
				token := line[i:j]
				d := &font.Drawer{Dst: img, Src: image.NewUniform(numberColor), Face: face}
				d.Dot = fixed.P(x, y+lineH)
				d.DrawString(token)
				x += len(token) * charW
				i = j
				continue
			}

			// Identifiers / keywords
			if isIdentStart(line[i]) {
				j := i
				for j < len(line) && isIdentPart(line[j]) {
					j++
				}
				token := line[i:j]
				var clr color.RGBA
				if goKeywords[token] {
					clr = keywordColor
				} else if goTypes[token] {
					clr = typeColor
				} else if j < len(line) && line[j] == '(' {
					clr = funcColor
				} else {
					clr = defaultColor
				}
				d := &font.Drawer{Dst: img, Src: image.NewUniform(clr), Face: face}
				d.Dot = fixed.P(x, y+lineH)
				d.DrawString(token)
				x += len(token) * charW
				i = j
				continue
			}

			// Operators / punctuation
			d := &font.Drawer{Dst: img, Src: image.NewUniform(keywordColor), Face: face}
			d.Dot = fixed.P(x, y+lineH)
			d.DrawString(string(line[i]))
			x += charW
			i++
		}

		y += lineH
	}

	f, err := os.Create(savePath)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		return 0, 0, err
	}
	return outW, imgH, nil
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentPart(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ---------------------------------------------------------------------------
// OpenAI helper
// ---------------------------------------------------------------------------

func askOpenAI(systemPrompt, userPrompt string) (string, error) {
	reqBody, _ := json.Marshal(map[string]interface{}{
		"model": "gpt-4o",
		"messages": []map[string]string{
			{"role": "system", "content": systemPrompt},
			{"role": "user", "content": userPrompt},
		},
	})
	req, _ := http.NewRequest("POST", "https://api.openai.com/v1/chat/completions", bytes.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer "+openAIKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("OpenAI request failed: %w", err)
	}
	defer resp.Body.Close()

	var result struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil || len(result.Choices) == 0 {
		return "", fmt.Errorf("failed to parse OpenAI response")
	}
	return strings.TrimSpace(result.Choices[0].Message.Content), nil
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

func handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	data := PageData{
		ELVoices:   listVoicesFromInworld(),
		HasOpenAI:  openAIKey != "",
		HasInworld: inworldKey != "",
	}
	templates.ExecuteTemplate(w, "index.html", data)
}

func handleSynthesize(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "Method not allowed", 405)
		return
	}

	var data struct {
		Text              string `json:"text"`
		VoiceID           string `json:"voice_id"`
		Rate              int    `json:"rate"`
		TTSEngine         string `json:"tts_engine"`
		ELVoiceID         string `json:"el_voice_id"`
		IWVoice           string `json:"iw_voice"`
		ImagePath         string `json:"image_path"`
		Orientation       string `json:"orientation"`
		Resolution        string `json:"resolution"`
		GenerateTextVideo bool   `json:"generate_text_video"`
	}
	if err := json.NewDecoder(r.Body).Decode(&data); err != nil {
		jsonError(w, "Invalid JSON", 400)
		return
	}

	text := strings.TrimSpace(data.Text)
	if text == "" {
		jsonError(w, "Text is required", 400)
		return
	}

	baseName := uuid.New().String()

	// Determine voice
	iwVoice := data.IWVoice
	if iwVoice == "" {
		iwVoice = data.ELVoiceID
	}
	if iwVoice == "" {
		iwVoice = "Cedric"
	}

	// Generate TTS
	mp3Path, wavPath, err := generateTTSAudio(text, iwVoice, baseName)
	if err != nil {
		jsonError(w, "TTS error: "+err.Error(), 500)
		return
	}
	_ = mp3Path

	result := map[string]string{
		"url":     "/static/audio/" + baseName + ".wav",
		"mp3_url": "/static/audio/" + baseName + ".mp3",
	}

	// Image video (OCR mode)
	if data.ImagePath != "" {
		fullImg := filepath.Join(audioDir, filepath.Base(data.ImagePath))
		if _, err := os.Stat(fullImg); err == nil {
			videoPath := filepath.Join(audioDir, baseName+".mp4")
			outW, outH := getResolution(data.Orientation, data.Resolution)

			audioDur, err := getAudioDuration(wavPath)
			if err != nil {
				jsonError(w, "ffprobe error: "+err.Error(), 500)
				return
			}
			targetDur := math.Min(audioDur, 150)

			// Get image dimensions with ffprobe
			dimOut, err := exec.Command("ffprobe", "-v", "error",
				"-select_streams", "v:0",
				"-show_entries", "stream=width,height",
				"-of", "csv=s=x:p=0",
				fullImg).Output()
			if err != nil {
				jsonError(w, "ffprobe image error", 500)
				return
			}
			dimParts := strings.Split(strings.TrimSpace(string(dimOut)), "x")
			imgW, _ := strconv.Atoi(dimParts[0])
			imgH, _ := strconv.Atoi(dimParts[1])

			scaleFactor := float64(outW) / float64(imgW)
			scaledH := int(float64(imgH) * scaleFactor)

			var vf string
			if scaledH <= outH {
				vf = fmt.Sprintf("scale=%d:%d,pad=%d:%d:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p",
					outW, scaledH, outW, outH)
			} else {
				scrollDist := scaledH - outH
				vf = fmt.Sprintf("scale=%d:%d,crop=%d:%d:0:'min(%d,(%d)*t/%.2f)',format=yuv420p",
					outW, scaledH, outW, outH, scrollDist, scrollDist, targetDur)
			}

			out, err := exec.Command("ffmpeg", "-y",
				"-loop", "1", "-i", fullImg,
				"-i", wavPath,
				"-c:v", "libx264", "-preset", "fast", "-crf", "23",
				"-c:a", "aac", "-b:a", "128k",
				"-vf", vf,
				"-r", "30",
				"-shortest", videoPath,
			).CombinedOutput()
			if err != nil {
				jsonError(w, "ffmpeg video error: "+string(out), 500)
				return
			}
			result["video_url"] = "/static/audio/" + baseName + ".mp4"
		}
	}

	// AI text video (highlighted frames)
	if data.GenerateTextVideo && result["video_url"] == "" {
		outW, outH := getResolution(data.Orientation, data.Resolution)

		audioDur, err := getAudioDuration(wavPath)
		if err != nil {
			jsonError(w, "ffprobe error: "+err.Error(), 500)
			return
		}

		videoPath := filepath.Join(audioDir, baseName+".mp4")

		frames, err := renderHighlightedFrames(text, outW, outH, audioDur, baseName)
		if err != nil {
			jsonError(w, "render frames error: "+err.Error(), 500)
			return
		}
		if err := makeVideoFromFrames(frames, wavPath, videoPath); err != nil {
			jsonError(w, err.Error(), 500)
			return
		}
		result["video_url"] = "/static/audio/" + baseName + ".mp4"
	}

	jsonOK(w, result)
}

func handleOCR(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "Method not allowed", 405)
		return
	}

	file, header, err := r.FormFile("image")
	if err != nil {
		jsonError(w, "No image uploaded", 400)
		return
	}
	defer file.Close()

	filename := uuid.New().String() + "_" + header.Filename
	savePath := filepath.Join(audioDir, filename)
	out, err := os.Create(savePath)
	if err != nil {
		jsonError(w, "Failed to save image", 500)
		return
	}
	io.Copy(out, file)
	out.Close()

	// Run tesseract
	tessOut, err := exec.Command("tesseract", savePath, "stdout").Output()
	if err != nil {
		jsonError(w, "Tesseract error: "+err.Error(), 500)
		return
	}
	text := strings.TrimSpace(string(tessOut))
	if text == "" {
		jsonError(w, "No text found in image", 400)
		return
	}

	jsonOK(w, map[string]string{
		"text":       text,
		"image_path": filename,
	})
}

func handleAskAI(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "Method not allowed", 405)
		return
	}
	if openAIKey == "" {
		jsonError(w, "OpenAI API key not configured", 400)
		return
	}

	var data struct {
		Question       string `json:"question"`
		TargetChars    int    `json:"target_chars"`
		TargetDuration int    `json:"target_duration"`
	}
	if err := json.NewDecoder(r.Body).Decode(&data); err != nil {
		jsonError(w, "Invalid JSON", 400)
		return
	}
	question := strings.TrimSpace(data.Question)
	if question == "" {
		jsonError(w, "Question is required", 400)
		return
	}

	targetChars := data.TargetChars
	if data.TargetDuration > 0 {
		targetChars = data.TargetDuration * 15
	}
	if targetChars == 0 {
		targetChars = 1700
	}
	if targetChars < 200 {
		targetChars = 200
	}
	if targetChars > 20000 {
		targetChars = 20000
	}

	systemPrompt := fmt.Sprintf(
		"You are a helpful assistant. Provide detailed, thorough answers suitable "+
			"for being read aloud as speech. Your response must be approximately "+
			"%d characters long. Elaborate with examples, context, and "+
			"explanation to reach the target length. Do not use markdown, bullet points, "+
			"or special formatting.", targetChars)

	answer, err := askOpenAI(systemPrompt, question)
	if err != nil {
		jsonError(w, err.Error(), 500)
		return
	}

	// Save to history
	history := loadHistory()
	newItem := HistoryItem{
		ID:          uuid.New().String()[:8],
		Question:    question,
		Answer:      answer,
		TargetChars: targetChars,
	}
	history = append([]HistoryItem{newItem}, history...)
	if len(history) > 50 {
		history = history[:50]
	}
	saveHistory(history)

	jsonOK(w, map[string]string{"text": answer})
}

func handleHistory(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet {
		jsonOK(w, loadHistory())
		return
	}
	jsonError(w, "Method not allowed", 405)
}

func handleHistoryDelete(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodDelete {
		jsonError(w, "Method not allowed", 405)
		return
	}
	// Extract ID from /history/{id}
	parts := strings.Split(r.URL.Path, "/")
	if len(parts) < 3 {
		jsonError(w, "Invalid path", 400)
		return
	}
	itemID := parts[len(parts)-1]

	history := loadHistory()
	var filtered []HistoryItem
	for _, h := range history {
		if h.ID != itemID {
			filtered = append(filtered, h)
		}
	}
	saveHistory(filtered)
	jsonOK(w, map[string]bool{"ok": true})
}

func handleCodeWalkthrough(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		jsonError(w, "Method not allowed", 405)
		return
	}
	if openAIKey == "" {
		jsonError(w, "OpenAI API key required for narration", 400)
		return
	}

	var data struct {
		ELVoiceID   string `json:"el_voice_id"`
		Orientation string `json:"orientation"`
		Resolution  string `json:"resolution"`
	}
	if err := json.NewDecoder(r.Body).Decode(&data); err != nil {
		jsonError(w, "Invalid JSON", 400)
		return
	}

	iwVoice := data.ELVoiceID
	if iwVoice == "" {
		iwVoice = "Cedric"
	}
	orientation := data.Orientation
	if orientation == "" {
		orientation = "landscape"
	}
	resolution := data.Resolution
	if resolution == "" {
		resolution = "1080p"
	}

	// Read our own source code
	codePath := filepath.Join(baseDir, "main.go")
	codeBytes, err := os.ReadFile(codePath)
	if err != nil {
		jsonError(w, "Failed to read source code: "+err.Error(), 500)
		return
	}
	code := string(codeBytes)

	// Get AI narration
	narration, err := askOpenAI(
		"You are narrating a code walkthrough video. The viewer is watching "+
			"syntax-highlighted Go code scroll by on screen. Describe what the "+
			"code does section by section, as if you're presenting it. Be engaging "+
			"and clear. Do not use markdown or special formatting. Speak naturally "+
			"as if talking to a developer watching the video. Your response should "+
			"be approximately 3000 characters to create a roughly 2-3 minute video.",
		"Narrate this Go code:\n\n"+code,
	)
	if err != nil {
		jsonError(w, "AI narration failed: "+err.Error(), 500)
		return
	}

	// Generate TTS
	baseName := uuid.New().String()
	mp3Path, wavPath, err := generateTTSAudio(narration, iwVoice, baseName)
	if err != nil {
		jsonError(w, "TTS error: "+err.Error(), 500)
		return
	}
	_ = mp3Path

	// Get audio duration
	audioDur, err := getAudioDuration(wavPath)
	if err != nil {
		jsonError(w, "ffprobe error: "+err.Error(), 500)
		return
	}

	// Render code image
	outW, outH := getResolution(orientation, resolution)
	codeImgPath := filepath.Join(audioDir, baseName+"_code.png")
	_, imgH, err := renderCodeImage(code, outW, outH, codeImgPath)
	if err != nil {
		jsonError(w, "render code image error: "+err.Error(), 500)
		return
	}

	// Generate scrolling video
	videoPath := filepath.Join(audioDir, baseName+".mp4")
	var vf string
	if imgH <= outH {
		vf = "format=yuv420p"
	} else {
		scrollDist := imgH - outH
		vf = fmt.Sprintf("crop=%d:%d:0:'min(%d,%d*t/%.2f)',format=yuv420p",
			outW, outH, scrollDist, scrollDist, audioDur)
	}

	out, err := exec.Command("ffmpeg", "-y",
		"-loop", "1", "-i", codeImgPath,
		"-i", wavPath,
		"-c:v", "libx264", "-preset", "fast", "-crf", "23",
		"-c:a", "aac", "-b:a", "128k",
		"-vf", vf,
		"-r", "30",
		"-shortest", videoPath,
	).CombinedOutput()
	os.Remove(codeImgPath)
	if err != nil {
		jsonError(w, "ffmpeg video error: "+string(out), 500)
		return
	}

	jsonOK(w, map[string]string{
		"url":       "/static/audio/" + baseName + ".wav",
		"mp3_url":   "/static/audio/" + baseName + ".mp3",
		"video_url": "/static/audio/" + baseName + ".mp4",
		"narration": narration,
	})
}
