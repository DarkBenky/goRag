// Start again i dont remember how it worked.
package main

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