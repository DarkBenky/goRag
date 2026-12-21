// Start again i dont remember how it worked.
package main

import (
	"fmt"
	"gorag/ragMath"
	"sqlite3"
)

const chunkPath = "./chunks"
const numGroups = 4
var db *sqlite3.DB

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
	db = sqlite3.Open(".db/embeddings.db")
}

func addRecordToDB(text string) int {
	
}

func (g *GroupManger) addEmbedding(embedding []float32) {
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
	closestGroup.embeddings = append(closestGroup.embeddings, Embedding{embedding: embedding})

	// update the centroid and bounding box of the group
	closestGroup.centroid = ragMath.Average(append([][]float32{closestGroup.centroid}, embedding))
	closestGroup.bBoxMin = ragMath.Min(closestGroup.bBoxMin, embedding)
	closestGroup.bBoxMax = ragMath.Max(closestGroup.bBoxMax, embedding)
}

func main() {
	var manager GroupManger
	manager.LoadGroups(4) // for now use embedding size of 4 for ease of testing

	for i := 0; i < 32; i++ {
		embedding := ragMath.RandomVector(4)
		manager.addEmbedding(embedding)
	}
}
