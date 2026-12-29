// Start again i dont remember how it worked.
package main

import (
	"cmp"
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"gorag/ragMath"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/labstack/echo/v5"
	"github.com/labstack/echo/v5/middleware"
	"modernc.org/sqlite"

	"net/http"
)

var addLock sync.Mutex
var dbLock sync.Mutex
var db *sql.DB
var numGroups int
var manager GroupManger
var cfg Config

type Embedding struct {
	embedding []float32
	dbRow     int
}

type Group struct {
	// metadata always in RAM
	Centroid []float32 `json:"centroid"`
	BBoxMin  []float32 `json:"bBoxMin"` // ideally two bBoxMin, bBoxMax of two groups should  not over lap
	BBoxMax  []float32 `json:"bBoxMax"`

	FileName         [32]byte `json:"fileName"`
	EmbeddingSize    int      `json:"embeddingSize"`
	FileSize         int      `json:"fileSize"`
	Count            int      `json:"count"`
	LoadedEmbeddings bool     `json:"loadedEmbeddings"`

	// embeddings only loaded when needed
	embeddings []Embedding `json:"-"`
}

type GroupManger struct {
	Groups []Group `json:"groups"`
}

type EmbeddingMatch struct {
	embedding []float32
	dbRow     int
	score     float32
	text      string
	metadata  string
}

func (g *GroupManger) SaveGroups(cfg Config) {
	if err := os.MkdirAll(cfg.GroupPath, 0o755); err != nil {
		log.Fatalf("create group dir: %v", err)
	}
	data, err := json.MarshalIndent(g, "", "  ")
	if err != nil {
		log.Fatalf("marshal groups: %v", err)
	}
	path := filepath.Join(cfg.GroupPath, "groups.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		log.Fatalf("write groups: %v", err)
	}
}

func (g *GroupManger) LoadGroups(cfg Config) {
	numGroups = cfg.GroupCount

	// Try to load groups from file
	path := filepath.Join(cfg.GroupPath, "groups.json")
	data, err := os.ReadFile(path)
	if err == nil {
		if err := json.Unmarshal(data, g); err != nil {
			log.Fatalf("unmarshal groups: %v", err)
		}
		numGroups = len(g.Groups)
	} else if !errors.Is(err, os.ErrNotExist) {
		log.Fatalf("read %s: %v", path, err)
	} else {
		fmt.Printf("Groups file %s does not exist, initializing new groups\n", path)
		g.Groups = make([]Group, numGroups)
		for i := 0; i < numGroups; i++ {
			group := &g.Groups[i]
			path := fmt.Sprintf("%s/group_%d.bin", cfg.ChunkPath, i)
			if len(path) > len(group.FileName) {
				fmt.Printf("group path %q truncated to %d bytes\n", path, len(group.FileName))
			}
			copy(group.FileName[:], path)
			group.EmbeddingSize = cfg.VecSize
			group.FileSize = 0
			group.Count = 0
			group.LoadedEmbeddings = false
			vec := ragMath.RandomVector(cfg.VecSize, 0.0, 0.6) // Most of embedding are in range of 0.0 to 0.6
			group.Centroid = vec
			group.BBoxMin = vec
			group.BBoxMax = vec
		}
		g.SaveGroups(cfg)
	}
	if err := os.MkdirAll(cfg.DbPath, 0o755); err != nil {
		log.Fatalf("create db dir: %v", err)
	}
	db, err = sql.Open("sqlite", cfg.DbPath+"/embeddings.db")
	if err != nil {
		log.Fatalf("open db: %v", err)
	}
	if _, err := db.Exec(`CREATE TABLE IF NOT EXISTS embeddings (
		id INTEGER PRIMARY KEY,
		hash TEXT NOT NULL UNIQUE,
		text TEXT NOT NULL,
		metadata TEXT NOT NULL DEFAULT '',
		group_id INTEGER NOT NULL,
		file_offset INTEGER NOT NULL
	)`); err != nil {
		log.Fatalf("create embeddings table: %v", err)
	}
	for _, column := range []string{"group_id", "file_offset"} {
		var count int
		if err := db.QueryRow("SELECT COUNT(*) FROM pragma_table_info('embeddings') WHERE name = ?", column).Scan(&count); err != nil {
			log.Fatalf("check embeddings column %s: %v", column, err)
		}
		if count == 0 {
			if _, err := db.Exec(fmt.Sprintf("ALTER TABLE embeddings ADD COLUMN %s INTEGER NOT NULL DEFAULT 0", column)); err != nil {
				log.Fatalf("add embeddings column %s: %v", column, err)
			}
		}
	}
}

func hashExists(hash string) bool {
	var id int
	err := db.QueryRow("SELECT id FROM embeddings WHERE hash = ?", hash).Scan(&id)
	if err == sql.ErrNoRows {
		return false
	}
	if err != nil {
		log.Fatalf("check hash: %v", err)
	}
	return true
}

func addRecordToDB(hash string, text string, metadata string, offset int, groupID int) (int, error) {
	dbLock.Lock()
	defer dbLock.Unlock()

	for attempt := 0; attempt < 5; attempt++ {
		stmt, err := db.Prepare("INSERT INTO embeddings (hash, text, metadata, group_id, file_offset) VALUES (?, ?, ?, ?, ?)")
		if err != nil {
			return 0, fmt.Errorf("prepare insert: %w", err)
		}

		res, execErr := stmt.Exec(hash, text, metadata, groupID, offset)
		closeErr := stmt.Close()
		if execErr != nil {
			err = execErr
		} else if closeErr != nil {
			return 0, fmt.Errorf("close insert statement: %w", closeErr)
		} else {
			id, err := res.LastInsertId()
			if err != nil {
				return 0, fmt.Errorf("last insert id: %w", err)
			}
			return int(id), nil
		}

		var sqliteErr *sqlite.Error
		if !errors.As(err, &sqliteErr) || (sqliteErr.Code() != 5 && sqliteErr.Code() != 6) || attempt == 4 {
			return 0, fmt.Errorf("insert text: %w", err)
		}
		time.Sleep(time.Duration(1<<attempt) * 50 * time.Millisecond)
	}
	return 0, errors.New("insert text: retry limit reached")
}

func fetchRecordFromDB(id int) (error, string, string) {
	var text string
	var metadata string
	err := db.QueryRow("SELECT text, metadata FROM embeddings WHERE id = ?", id).Scan(&text, &metadata)
	if err != nil {
		return fmt.Errorf("fetch record from db: %v", err), "", ""
	}
	return nil, text, metadata
}

func addRecordToFile(embedding []float32, g *Group) int {
	if err := os.MkdirAll(cfg.ChunkPath, 0o755); err != nil {
		log.Fatalf("create chunk dir: %v", err)
	}

	fileName := string(g.FileName[:])
	if i := strings.IndexByte(fileName, 0); i >= 0 {
		fileName = fileName[:i]
	}
	file, err := os.OpenFile(fileName, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		log.Fatalf("open group file: %v", err)
	}
	defer file.Close()

	offset, err := file.Seek(0, io.SeekEnd)
	if err != nil {
		log.Fatalf("find group file end: %v", err)
	}
	if err := binary.Write(file, binary.LittleEndian, embedding); err != nil {
		log.Fatalf("write embedding: %v", err)
	}

	g.FileSize += 4 * len(embedding)
	g.Count++
	return int(offset)
}

func removeLastRecordFromFile(g *Group, offset int) error {
	fileName := string(g.FileName[:])
	if i := strings.IndexByte(fileName, 0); i >= 0 {
		fileName = fileName[:i]
	}
	file, err := os.OpenFile(fileName, os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("open group file for rollback: %w", err)
	}
	defer file.Close()

	if err := file.Truncate(int64(offset)); err != nil {
		return fmt.Errorf("truncate group file: %w", err)
	}
	g.FileSize = offset
	g.Count--
	return nil
}

func (g *GroupManger) addEmbedding(hash string, embedding []float32, text string, metadata string) error {
	addLock.Lock()
	defer addLock.Unlock()
	matchingGroups := make([]*Group, 0, numGroups/4)
	for i := 0; i < numGroups; i++ {
		group := &g.Groups[i]
		if ragMath.IsPointInBBox(embedding, group.BBoxMin, group.BBoxMax) {
			matchingGroups = append(matchingGroups, group)
		}
	}

	var closestGroup *Group
	if len(matchingGroups) == 0 {
		fmt.Println("No matching groups found for embedding, we need to find closest group")
		closestGroup = &g.Groups[0]
		for i := 0; i < numGroups; i++ {
			group := &g.Groups[i]
			if ragMath.DotProductNative(embedding, group.Centroid) > ragMath.DotProductNative(embedding, closestGroup.Centroid) {
				closestGroup = group
			}
		}
	} else {
		fmt.Printf("Found %d matching groups for embedding\n", len(matchingGroups))
		closestGroup = matchingGroups[0]
		for _, group := range matchingGroups {
			if ragMath.DotProductNative(embedding, group.Centroid) > ragMath.DotProductNative(embedding, closestGroup.Centroid) {
				closestGroup = group
			}
		}
	}

	fmt.Printf("Adding embedding to group with centroid: [%s]\n", formatVector(closestGroup.Centroid))
	offset := addRecordToFile(embedding, closestGroup)
	groupID := 0
	for i := range g.Groups {
		if closestGroup == &g.Groups[i] {
			groupID = i
			break
		}
	}
	idx, err := addRecordToDB(hash, text, metadata, offset, groupID)
	if err != nil {
		if rollbackErr := removeLastRecordFromFile(closestGroup, offset); rollbackErr != nil {
			return fmt.Errorf("add database record: %v; rollback file: %w", err, rollbackErr)
		}
		return fmt.Errorf("add database record: %w", err)
	}

	closestGroup.embeddings = append(closestGroup.embeddings, Embedding{embedding: embedding, dbRow: idx})

	// update the centroid and bounding box of the group
	if closestGroup.Count == 1 {
		closestGroup.Centroid = embedding
		closestGroup.BBoxMin = embedding
		closestGroup.BBoxMax = embedding
	} else {
		closestGroup.Centroid = ragMath.UpdatedAverage(closestGroup.Centroid, embedding, len(closestGroup.embeddings)-1)
		closestGroup.BBoxMin = ragMath.Min(closestGroup.BBoxMin, embedding)
		closestGroup.BBoxMax = ragMath.Max(closestGroup.BBoxMax, embedding)
	}
	return nil
}

// TODO: Update this function so it is no dependant on the in memory embeddings
func (g *GroupManger) findClosestMatches(embedding []float32, topK int) []EmbeddingMatch {
	matchingGroups := make([]*Group, 0, numGroups/4)

	for i := 0; i < numGroups; i++ {
		group := &g.Groups[i]
		if ragMath.IsPointInBBox(embedding, group.BBoxMin, group.BBoxMax) {
			matchingGroups = append(matchingGroups, group)
		}
	}

	var closestGroup *Group
	if len(matchingGroups) == 0 {
		fmt.Println("No matching groups found for embedding, we need to find closest group")
		closestGroup = &g.Groups[0]
		for i := 0; i < numGroups; i++ {
			group := &g.Groups[i]
			if ragMath.DotProductNative(embedding, group.Centroid) > ragMath.DotProductNative(embedding, closestGroup.Centroid) {
				closestGroup = group
			}
		}
	} else {
		fmt.Printf("Found %d matching groups for embedding\n", len(matchingGroups))
		closestGroup = matchingGroups[0]
		for _, group := range matchingGroups {
			if ragMath.DotProductNative(embedding, group.Centroid) > ragMath.DotProductNative(embedding, closestGroup.Centroid) {
				closestGroup = group
			}
		}
	}

	if len(closestGroup.embeddings) == 0 {
		return nil
	}
	if topK < 0 {
		panic(fmt.Sprintf("topK must be non-negative, got %d", topK))
	}
	if topK == 0 {
		return nil
	}
	if len(closestGroup.embeddings) == 0 {
		return nil
	}

	matches := make([]EmbeddingMatch, 0, len(closestGroup.embeddings))
	for _, emb := range closestGroup.embeddings {
		matches = append(matches, EmbeddingMatch{
			embedding: emb.embedding,
			dbRow:     emb.dbRow,
			score:     ragMath.DotProductNative(embedding, emb.embedding),
		})
	}

	slices.SortFunc(matches, func(a, b EmbeddingMatch) int {
		return cmp.Compare(b.score, a.score)
	})

	if topK > len(matches) {
		topK = len(matches)
	}
	matches = matches[:topK]

	for i := range matches {
		err, text, metadata := fetchRecordFromDB(matches[i].dbRow)
		if err != nil {
			panic(fmt.Sprintf("failed to fetch record from db: %v", err))
		}
		matches[i].text = text
		matches[i].metadata = metadata
	}
	return matches
}

func (g *GroupManger) findClosestMatch(embedding []float32, topK int) EmbeddingMatch {
	matchingGroups := make([]*Group, 0, numGroups/4)

	for i := 0; i < numGroups; i++ {
		group := &g.Groups[i]
		if ragMath.IsPointInBBox(embedding, group.BBoxMin, group.BBoxMax) {
			matchingGroups = append(matchingGroups, group)
		}
	}

	var closestGroup *Group
	if len(matchingGroups) == 0 {
		fmt.Println("No matching groups found for embedding, we need to find closest group")
		closestGroup = &g.Groups[0]
		for i := 0; i < numGroups; i++ {
			group := &g.Groups[i]
			if ragMath.DotProductNative(embedding, group.Centroid) > ragMath.DotProductNative(embedding, closestGroup.Centroid) {
				closestGroup = group
			}
		}
	} else {
		fmt.Printf("Found %d matching groups for embedding\n", len(matchingGroups))
		closestGroup = matchingGroups[0]
		for _, group := range matchingGroups {
			if ragMath.DotProductNative(embedding, group.Centroid) > ragMath.DotProductNative(embedding, closestGroup.Centroid) {
				closestGroup = group
			}
		}
	}

	if len(closestGroup.embeddings) == 0 {
		return EmbeddingMatch{}
	}
	if topK == 0 {
		return EmbeddingMatch{}
	}

	bestScore := float32(math.Inf(-1))
	bestMatch := EmbeddingMatch{}
	for _, emb := range closestGroup.embeddings {
		score := ragMath.DotProductNative(embedding, emb.embedding)
		if score > bestScore {
			bestScore = score
			bestMatch = EmbeddingMatch{
				embedding: emb.embedding,
				dbRow:     emb.dbRow,
				score:     score,
			}
		}
	}
	err, text, metadata := fetchRecordFromDB(bestMatch.dbRow)
	if err != nil {
		panic(fmt.Sprintf("failed to fetch record from db: %v", err))
	}
	bestMatch.text = text
	bestMatch.metadata = metadata
	return bestMatch
}

func validateEmbeddingSize(embedding []float32) bool {
	return len(embedding) == cfg.VecSize
}

func formatVector(v []float32) string {
	const head, tail = 5, 2
	if len(v) <= head+tail {
		parts := make([]string, len(v))
		for i, f := range v {
			parts[i] = fmt.Sprintf("%.2f", f)
		}
		return strings.Join(parts, ", ")
	}
	parts := make([]string, 0, head+tail+1)
	for _, f := range v[:head] {
		parts = append(parts, fmt.Sprintf("%.2f", f))
	}
	parts = append(parts, "...")
	for _, f := range v[len(v)-tail:] {
		parts = append(parts, fmt.Sprintf("%.2f", f))
	}
	return strings.Join(parts, ", ")
}

func clearDB() {
	fmt.Println("Clearing database and group files...")
	files, err := filepath.Glob(filepath.Join(cfg.ChunkPath, "group_*.bin"))
	if err != nil {
		log.Fatalf("find group files: %v", err)
	}
	for _, fileName := range files {
		if err := os.Remove(fileName); err != nil {
			log.Fatalf("remove group file %q: %v", fileName, err)
		}
	}

	for i := range manager.Groups {
		manager.Groups[i].FileSize = 0
		manager.Groups[i].Count = 0
		manager.Groups[i].embeddings = nil
	}

	if _, err := db.Exec("DELETE FROM embeddings"); err != nil {
		log.Fatalf("clear db: %v", err)
	}

	files, err = filepath.Glob(filepath.Join(cfg.GroupPath, "groups.json"))
	if err != nil {
		log.Fatalf("find groups.json: %v", err)
	}
	for _, fileName := range files {
		if err := os.Remove(fileName); err != nil {
			log.Fatalf("remove groups.json %q: %v", fileName, err)
		}
	}
	manager.SaveGroups(cfg)
}

func main() {
	cfg = loadConfig(".env")

	manager.LoadGroups(cfg)

	// for i := 0; i < 32; i++ {
	// 	embedding := ragMath.RandomVector(cfg.VecSize)
	// 	manager.addEmbedding(embedding, fmt.Sprintf("Embedding %d", i), fmt.Sprintf("metadata %d", i))
	// }

	// println("Finding closest match for a random embedding:")
	// randomEmbedding := ragMath.RandomVector(cfg.VecSize)
	// match := manager.findClosestMatch(randomEmbedding, 1)
	// fmt.Printf("Closest match: `%v` with score %f\n", match.text, match.score)

	clearDB()

	db.SetMaxOpenConns(1)

	e := echo.New()
	e.Use(middleware.RequestLogger())
	e.Use(middleware.Recover())

	e.POST("/api/add", postAddEmbedding)
	e.GET("/api/vectors", getVectors)

	addr := fmt.Sprintf(":%d", cfg.Port)
	if err := e.Start(addr); err != nil {
		log.Fatalf("server error: %v", err)
	}
}

func postAddEmbedding(c *echo.Context) error {
	var req struct {
		Hash      string    `json:"hash"`
		Text      string    `json:"text"`
		Metadata  string    `json:"metadata"`
		Embedding []float32 `json:"embedding"`
	}

	if err := c.Bind(&req); err != nil {
		return err
	}

	if req.Hash == "" {
		return echo.NewHTTPError(http.StatusBadRequest, "hash is required")
	}

	if !validateEmbeddingSize(req.Embedding) {
		return echo.NewHTTPError(http.StatusBadRequest, "embedding size must match config")
	}

	if hashExists(req.Hash) {
		return echo.NewHTTPError(http.StatusConflict, "embedding with this hash already exists")
	}

	if err := manager.addEmbedding(req.Hash, req.Embedding, req.Text, req.Metadata); err != nil {
		return echo.NewHTTPError(http.StatusInternalServerError, err.Error())
	}
	return c.NoContent(http.StatusOK)
}

func appendVector(dst []byte, v []float32) []byte {
	for _, f := range v {
		dst = binary.LittleEndian.AppendUint32(dst, math.Float32bits(f))
	}
	return dst
}

// Binary layout: uint32 n, uint32 dim, uint32 counts[n],
// float32 centroids[n][dim], float32 bBoxMin[n][dim], float32 bBoxMax[n][dim].
func getVectors(c *echo.Context) error {
	n := len(manager.Groups)
	dim := cfg.VecSize
	buf := make([]byte, 0, 8+4*n+3*4*n*dim)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(n))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(dim))
	for i := range manager.Groups {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(manager.Groups[i].Count))
	}
	for i := range manager.Groups {
		buf = appendVector(buf, manager.Groups[i].Centroid)
	}
	for i := range manager.Groups {
		buf = appendVector(buf, manager.Groups[i].BBoxMin)
	}
	for i := range manager.Groups {
		buf = appendVector(buf, manager.Groups[i].BBoxMax)
	}
	return c.Blob(http.StatusOK, "application/octet-stream", buf)
}
