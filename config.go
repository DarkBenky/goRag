package main

import (
	"os"
	"strconv"
	"strings"
)

type Config struct {
	GroupCount int
	VecSize    int
	DbPath     string
	ChunkPath  string
	GroupPath  string
	Port       int
}

func loadConfig(path string) Config {
	values := readEnvFile(path)

	return Config{
		GroupCount: envInt(values, "groupCount", 8192),
		VecSize:    envInt(values, "vecSize", 1024),
		DbPath:     envValueOr(values, "dbPath", "./.db"),
		ChunkPath:  envValueOr(values, "chunkPath", "./chunks"),
		GroupPath:  envValueOr(values, "groupPath", "./groups"),
		Port:       envInt(values, "port", 8080),
	}
}

func readEnvFile(path string) map[string]string {
	values := make(map[string]string)

	data, err := os.ReadFile(path)
	if err != nil {
		return values
	}

	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		values[strings.ToUpper(strings.TrimSpace(key))] = strings.Trim(strings.TrimSpace(value), `"'`)
	}
	return values
}

func envValue(values map[string]string, key string) (string, bool) {
	if value := os.Getenv(key); value != "" {
		return value, true
	}
	value, ok := values[strings.ToUpper(key)]
	return value, ok
}

func envValueOr(values map[string]string, key string, def string) string {
	value, ok := envValue(values, key)
	if !ok {
		return def
	}
	return value
}

func envInt(values map[string]string, key string, def int) int {
	value, ok := envValue(values, key)
	if !ok {
		return def
	}
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil {
		return def
	}
	return n
}
