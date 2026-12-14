package grpc

import (
	"fmt"
	"github.com/Trendyol/go-triton-client/base"
	"github.com/Trendyol/go-triton-client/client/grpc/grpc_generated_v2"
	"log"
)

// InferInput is the gRPC implementation of the base.InferInput interface.
type InferInput struct {
	*base.BaseInferInput
}

// NewInferInput creates a new gRPC InferInput instance with the given parameters.
func NewInferInput(name string, datatype string, shape []int64, parameters map[string]any) base.InferInput {
	if parameters == nil {
		parameters = make(map[string]any)
	}
	return &InferInput{
		BaseInferInput: &base.BaseInferInput{
			Name:       name,
			Shape:      shape,
			Datatype:   datatype,
			Parameters: parameters,
		},
	}
}

func (input *InferInput) GetBinaryData() []byte {
	return input.RawData
}

func (input *InferInput) GetTensor() any {
	inputTensor := &grpc_generated_v2.ModelInferRequest_InferInputTensor{
		Name:     input.Name,
		Datatype: input.Datatype,
		Shape:    input.Shape,
	}

	// If raw data is present, return the tensor directly.
	if len(input.RawData) > 0 {
		return inputTensor
	}

	contents := &grpc_generated_v2.InferTensorContents{}
	var err error

	switch input.Datatype {
	case "UINT8":
		contents.UintContents, err = convertAndWidenSlice[uint8, uint32](input.Data)
	case "UINT16":
		contents.UintContents, err = convertAndWidenSlice[uint16, uint32](input.Data)
	case "UINT32":
		contents.UintContents, err = convertSlice[uint32](input.Data)
	case "UINT64":
		contents.Uint64Contents, err = convertSlice[uint64](input.Data)
	case "INT8":
		contents.IntContents, err = convertAndWidenSlice[int8, int32](input.Data)
	case "INT16":
		contents.IntContents, err = convertAndWidenSlice[int16, int32](input.Data)
	case "INT32":
		contents.IntContents, err = convertSlice[int32](input.Data)
	case "INT64":
		contents.Int64Contents, err = convertSlice[int64](input.Data)
	case "FP32":
		contents.Fp32Contents, err = convertSlice[float32](input.Data)
	case "FP64":
		contents.Fp64Contents, err = convertSlice[float64](input.Data)
	case "BOOL":
		contents.BoolContents, err = convertSlice[bool](input.Data)
	case "BYTES":
		contents.BytesContents, err = convertBytesSlice(input.Data)
	default:
		contents = nil
		log.Printf("unsupported datatype: %s", input.Datatype)
	}

	if err != nil {
		contents = nil
		log.Printf("failed to set data: %v", err)
	}
	inputTensor.Contents = contents

	return inputTensor
}

// convertAndWidenSlice converts a slice of []any holding From elements directly into []To in a single pass.
func convertAndWidenSlice[From ~int8 | ~int16 | ~uint8 | ~uint16, To ~int32 | ~uint32](data []any) ([]To, error) {
	result := make([]To, len(data))
	for i, v := range data {
		converted, ok := v.(From)
		if !ok {
			return nil, fmt.Errorf("cannot convert element at index %d: %T cannot be converted to target type", i, v)
		}
		result[i] = To(converted)
	}
	return result, nil
}

// convertBytesSlice converts a slice of []any holding string or []byte elements into [][]byte in a single pass.
func convertBytesSlice(data []any) ([][]byte, error) {
	result := make([][]byte, len(data))
	for i, v := range data {
		switch val := v.(type) {
		case string:
			result[i] = []byte(val)
		case []byte:
			result[i] = val
		default:
			return nil, fmt.Errorf("cannot convert element at index %d: %T cannot be converted to target type", i, v)
		}
	}
	return result, nil
}

// convertSlice converts a slice of type []any to []T. It returns an error if any element
// in the slice cannot be asserted to type T.
func convertSlice[T any](data []any) ([]T, error) {
	result := make([]T, len(data))
	for i, v := range data {
		converted, ok := v.(T)
		if !ok {
			return nil, fmt.Errorf("cannot convert element at index %d: %T cannot be converted to target type", i, v)
		}
		result[i] = converted
	}
	return result, nil
}
