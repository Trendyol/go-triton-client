package postprocess

import (
	"errors"
)

// Converter defines methods for converting slices.
type Converter interface {
	Float64ToFloat32Slice3D(input [][][]float64) [][][]float32
	Float64ToFloat32Slice2D(input [][]float64) [][]float32
}

// Pooling defines methods for performing mean pooling on token embeddings.
type Pooling interface {
	MeanPoolingFloat64Slice3D(tokenEmbeddings [][][]float64, attentionMask [][]int64) ([][]float64, error)
	MeanPoolingFloat32Slice3D(tokenEmbeddings [][][]float32, attentionMask [][]int64) ([][]float32, error)
}

// PostprocessManager aggregates Converter and Pooling interfaces.
type PostprocessManager interface {
	Converter
	Pooling
}

// postprocessManager is the concrete implementation of PostprocessManager.
type postprocessManager struct{}

// NewPostprocessManager creates and returns a new instance of postprocessManager.
func NewPostprocessManager() PostprocessManager {
	return &postprocessManager{}
}

// Float64ToFloat32Slice3D converts a 3D slice of float64 to a 3D slice of float32.
func (pm *postprocessManager) Float64ToFloat32Slice3D(input [][][]float64) [][][]float32 {
	xLen := len(input)
	output := make([][][]float32, xLen)
	if xLen == 0 {
		return output
	}

	totalMid := 0
	totalElems := 0
	for i := range input {
		totalMid += len(input[i])
		for j := range input[i] {
			totalElems += len(input[i][j])
		}
	}

	mid := make([][]float32, totalMid)
	flat := make([]float32, totalElems)
	midOffset := 0
	flatOffset := 0
	for i := range input {
		yLen := len(input[i])
		output[i] = mid[midOffset : midOffset+yLen : midOffset+yLen]
		midOffset += yLen
		for j := range input[i] {
			zLen := len(input[i][j])
			row := flat[flatOffset : flatOffset+zLen : flatOffset+zLen]
			flatOffset += zLen
			for k, v := range input[i][j] {
				row[k] = float32(v)
			}
			output[i][j] = row
		}
	}
	return output
}

// Float64ToFloat32Slice2D converts a 2D slice of float64 to a 2D slice of float32.
func (pm *postprocessManager) Float64ToFloat32Slice2D(input [][]float64) [][]float32 {
	xLen := len(input)
	output := make([][]float32, xLen)
	if xLen == 0 {
		return output
	}

	totalElems := 0
	for i := range input {
		totalElems += len(input[i])
	}

	flat := make([]float32, totalElems)
	offset := 0
	for i := range input {
		yLen := len(input[i])
		row := flat[offset : offset+yLen : offset+yLen]
		offset += yLen
		for j, v := range input[i] {
			row[j] = float32(v)
		}
		output[i] = row
	}
	return output
}

// MeanPoolingFloat64Slice3D performs mean pooling on float64 token embeddings.
func (pm *postprocessManager) MeanPoolingFloat64Slice3D(tokenEmbeddings [][][]float64, attentionMask [][]int64) ([][]float64, error) {
	return performMeanPooling[float64](tokenEmbeddings, attentionMask)
}

// MeanPoolingFloat32Slice3D performs mean pooling on float32 token embeddings.
func (pm *postprocessManager) MeanPoolingFloat32Slice3D(tokenEmbeddings [][][]float32, attentionMask [][]int64) ([][]float32, error) {
	return performMeanPooling[float32](tokenEmbeddings, attentionMask)
}

// performMeanPooling is a generic function to perform mean pooling on token embeddings.
func performMeanPooling[T float32 | float64](tokenEmbeddings [][][]T, attentionMask [][]int64) ([][]T, error) {
	if len(tokenEmbeddings) == 0 || len(attentionMask) == 0 {
		return nil, errors.New("empty input slices")
	}

	batchSize := len(tokenEmbeddings)
	sequenceLength := len(tokenEmbeddings[0])

	if err := validateDimensions(tokenEmbeddings, attentionMask, batchSize, sequenceLength); err != nil {
		return nil, err
	}

	embeddingSize := len(tokenEmbeddings[0][0])

	// Allocate output in a single contiguous backing slice and divide in-place.
	flat := make([]T, batchSize*embeddingSize)
	meanEmbeddings := make([][]T, batchSize)
	epsilon := T(1e-9)

	for i := 0; i < batchSize; i++ {
		out := flat[i*embeddingSize : (i+1)*embeddingSize : (i+1)*embeddingSize]
		meanEmbeddings[i] = out

		var sumMask T
		batchEmbeddings := tokenEmbeddings[i]
		batchMask := attentionMask[i]

		for j := 0; j < sequenceLength; j++ {
			mask := batchMask[j]
			if mask == 0 {
				continue
			}
			vec := batchEmbeddings[j]
			if mask == 1 {
				sumMask += 1
				for k, v := range vec {
					out[k] += v
				}
			} else {
				maskValue := T(mask)
				sumMask += maskValue
				for k, v := range vec {
					out[k] += v * maskValue
				}
			}
		}

		if sumMask < epsilon {
			sumMask = epsilon
		}
		if sumMask != 1 {
			for k := range out {
				out[k] /= sumMask
			}
		}
	}

	return meanEmbeddings, nil
}

// validateDimensions checks if the dimensions of tokenEmbeddings and attentionMask are consistent.
func validateDimensions[T float32 | float64](tokenEmbeddings [][][]T, attentionMask [][]int64, batchSize, sequenceLength int) error {
	if len(attentionMask) != batchSize {
		return errors.New("mismatched batch size between tokenEmbeddings and attentionMask")
	}
	if sequenceLength == 0 {
		return errors.New("empty sequence in tokenEmbeddings")
	}
	embeddingSize := len(tokenEmbeddings[0][0])
	for i := 0; i < batchSize; i++ {
		if len(tokenEmbeddings[i]) != sequenceLength {
			return errors.New("mismatched sequence length in tokenEmbeddings")
		}
		if len(attentionMask[i]) != sequenceLength {
			return errors.New("mismatched sequence length in attentionMask")
		}
		for j := 0; j < sequenceLength; j++ {
			if len(tokenEmbeddings[i][j]) == 0 {
				return errors.New("embedding vector cannot be empty")
			}
			if len(tokenEmbeddings[i][j]) != embeddingSize {
				return errors.New("mismatched embedding size in tokenEmbeddings")
			}
		}
	}
	return nil
}
