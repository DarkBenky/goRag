// Start again i dont remember how it worked.
package main

import (
	"cmp"
	"database/sql"
	"fmt"
	"gorag/ragMath"
	"log"
	"math"
	"os"
	"slices"

	_ "modernc.org/sqlite"
)

const chunkPath = "./chunks"
const numGroups = 4

var db *sql.DB

type Embedding struct {
	embedding []float32
	dbRow     int
}

type Group struct {
	// metadata always in RAM
	centroid []float32
	bBoxMin  []float32 // ideally two bBoxMin, bBoxMax of two groups should  not over lap
	bBoxMax  []float32

	fileName         [32]byte
	embeddingSize    int
	fileSize         int
	loadedEmbeddings bool

	// embeddings only loaded when needed
	embeddings []Embedding
}

type GroupManger struct {
	groups [numGroups]Group
}

type EmbeddingMatch struct {
	embedding []float32
	dbRow     int
	score     float32
	text      string
	metadata  string
}

func (g *GroupManger) LoadGroups(embeddingSize int) {
	for i := 0; i < numGroups; i++ {
		group := &g.groups[i]
		path := fmt.Sprintf("%s/group_%d.bin", chunkPath, i)
		if len(path) > len(group.fileName) {
			fmt.Printf("group path %q truncated to %d bytes\n", path, len(group.fileName))
		}
		copy(group.fileName[:], path)
		group.embeddingSize = embeddingSize
		group.fileSize = 0
		group.loadedEmbeddings = false
		vec := ragMath.RandomVector(embeddingSize)
		group.centroid = vec
		group.bBoxMin = vec
		group.bBoxMax = vec
	}
	if err := os.MkdirAll(".db", 0o755); err != nil {
		log.Fatalf("create db dir: %v", err)
	}
	var err error
	db, err = sql.Open("sqlite", ".db/embeddings.db")
	if err != nil {
		log.Fatalf("open db: %v", err)
	}
	if _, err := db.Exec(`CREATE TABLE IF NOT EXISTS embeddings (
		id INTEGER PRIMARY KEY,
		text TEXT NOT NULL,
		metadata TEXT NOT NULL DEFAULT ''
	)`); err != nil {
		log.Fatalf("create embeddings table: %v", err)
	}
}

func addRecordToDB(text string, metadata string) int {
	stmt, err := db.Prepare("INSERT INTO embeddings (text, metadata) VALUES (?, ?)")
	if err != nil {
		log.Fatalf("prepare insert: %v", err)
	}
	defer stmt.Close()
	res, err := stmt.Exec(text, metadata)
	if err != nil {
		log.Fatalf("insert text: %v", err)
	}
	id, err := res.LastInsertId()
	if err != nil {
		log.Fatalf("last insert id: %v", err)
	}
	return int(id)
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

func (g *GroupManger) addEmbedding(embedding []float32, text string, metadata string) {
	matchingGroups := make([]*Group, 0, numGroups/4)
	for i := 0; i < numGroups; i++ {
		group := &g.groups[i]
		if ragMath.IsPointInBBox(embedding, group.bBoxMin, group.bBoxMax) {
			matchingGroups = append(matchingGroups, group)
		}
	}

	var closestGroup *Group
	if len(matchingGroups) == 0 {
		fmt.Println("No matching groups found for embedding, we need to find closest group")
		closestGroup = &g.groups[0]
		for i := 0; i < numGroups; i++ {
			group := &g.groups[i]
			if ragMath.DotProductNative(embedding, group.centroid) > ragMath.DotProductNative(embedding, closestGroup.centroid) {
				closestGroup = group
			}
		}
	} else {
		fmt.Printf("Found %d matching groups for embedding\n", len(matchingGroups))
		closestGroup = matchingGroups[0]
		for _, group := range matchingGroups {
			if ragMath.DotProductNative(embedding, group.centroid) > ragMath.DotProductNative(embedding, closestGroup.centroid) {
				closestGroup = group
			}
		}
	}

	fmt.Printf("Adding embedding to group with centroid: %v\n", closestGroup.centroid)
	idx := addRecordToDB(text, metadata)
	closestGroup.embeddings = append(closestGroup.embeddings, Embedding{embedding: embedding, dbRow: idx})

	// update the centroid and bounding box of the group
	closestGroup.centroid = ragMath.UpdatedAverage(closestGroup.centroid, embedding, len(closestGroup.embeddings)-1)
	closestGroup.bBoxMin = ragMath.Min(closestGroup.bBoxMin, embedding)
	closestGroup.bBoxMax = ragMath.Max(closestGroup.bBoxMax, embedding)
}

func (g *GroupManger) findClosestMatches(embedding []float32, topK int) []EmbeddingMatch {
	matchingGroups := make([]*Group, 0, numGroups/4)

	for i := 0; i < numGroups; i++ {
		group := &g.groups[i]
		if ragMath.IsPointInBBox(embedding, group.bBoxMin, group.bBoxMax) {
			matchingGroups = append(matchingGroups, group)
		}
	}

	var closestGroup *Group
	if len(matchingGroups) == 0 {
		fmt.Println("No matching groups found for embedding, we need to find closest group")
		closestGroup = &g.groups[0]
		for i := 0; i < numGroups; i++ {
			group := &g.groups[i]
			if ragMath.DotProductNative(embedding, group.centroid) > ragMath.DotProductNative(embedding, closestGroup.centroid) {
				closestGroup = group
			}
		}
	} else {
		fmt.Printf("Found %d matching groups for embedding\n", len(matchingGroups))
		closestGroup = matchingGroups[0]
		for _, group := range matchingGroups {
			if ragMath.DotProductNative(embedding, group.centroid) > ragMath.DotProductNative(embedding, closestGroup.centroid) {
				closestGroup = group
			}
		}
	}

	if len(closestGroup.embeddings) == 0 {
		panic(fmt.Sprintf("group with centroid %v has no embeddings", closestGroup.centroid))
	}
	if topK < 0 {
		panic(fmt.Sprintf("topK must be non-negative, got %d", topK))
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
		group := &g.groups[i]
		if ragMath.IsPointInBBox(embedding, group.bBoxMin, group.bBoxMax) {
			matchingGroups = append(matchingGroups, group)
		}
	}

	var closestGroup *Group
	if len(matchingGroups) == 0 {
		fmt.Println("No matching groups found for embedding, we need to find closest group")
		closestGroup = &g.groups[0]
		for i := 0; i < numGroups; i++ {
			group := &g.groups[i]
			if ragMath.DotProductNative(embedding, group.centroid) > ragMath.DotProductNative(embedding, closestGroup.centroid) {
				closestGroup = group
			}
		}
	} else {
		fmt.Printf("Found %d matching groups for embedding\n", len(matchingGroups))
		closestGroup = matchingGroups[0]
		for _, group := range matchingGroups {
			if ragMath.DotProductNative(embedding, group.centroid) > ragMath.DotProductNative(embedding, closestGroup.centroid) {
				closestGroup = group
			}
		}
	}

	if len(closestGroup.embeddings) == 0 {
		panic(fmt.Sprintf("group with centroid %v has no embeddings", closestGroup.centroid))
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

func main() {
	var manager GroupManger
	manager.LoadGroups(4) // for now use embedding size of 4 for ease of testing

	for i := 0; i < 32; i++ {
		embedding := ragMath.RandomVector(4)
		manager.addEmbedding(embedding, fmt.Sprintf("Embedding %d", i), fmt.Sprintf("metadata %d", i))
	}

	println("Finding closest match for a random embedding:")
	randomEmbedding := ragMath.RandomVector(4)
	match := manager.findClosestMatch(randomEmbedding, 1)
	fmt.Printf("Closest match: `%v` with score %f\n", match.text, match.score)
}
