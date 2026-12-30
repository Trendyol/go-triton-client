package grpc

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/Trendyol/go-triton-client/client/grpc/grpc_generated_v2"
	"github.com/Trendyol/go-triton-client/mocks"

	"go.uber.org/mock/gomock"
)

func TestNewInferResult_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	result, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if result == nil {
		t.Error("Expected result, got nil")
	}
}

func TestNewInferResult_InvalidResponseType(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	mockResponseWrapper.EXPECT().GetResponse().Return("invalid_response").Times(1)

	result, err := NewInferResult(mockResponseWrapper, true)
	if err == nil {
		t.Error("Expected error, got nil")
	}
	if err.Error() != "invalid response type" {
		t.Errorf("Expected error 'invalid response type', got %v", err)
	}
	if result != nil {
		t.Error("Expected result to be nil")
	}
}

func TestNewInferResult_Verbose(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	result, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if result == nil {
		t.Error("Expected result, got nil")
	}
}

func TestNewInferResult_NoOutputs(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:         "test_model",
		ModelVersion:      "1",
		Outputs:           []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{},
		RawOutputContents: [][]byte{},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	result, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if result == nil {
		t.Error("Expected result, got nil")
	}
}

func TestInferResult_AsFloat16Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP16",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsFloat16Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsFloat16Slice32_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP16",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsFloat16Slice32("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsFloat32Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsFloat32Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsFloat64Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP64",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsFloat64Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsInt8Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "INT8",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, int8(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsInt8Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsInt16Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "INT16",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, int16(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsInt16Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsInt32Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "INT32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, int32(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsInt32Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsInt64Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "INT64",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, int64(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsInt64Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsUint8Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "UINT8",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, uint8(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsUint8Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsUint16Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "UINT16",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, uint16(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsUint16Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsUint32Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "UINT32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, uint32(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsUint32Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsUint64Slice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "UINT64",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, uint64(16))},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsUint64Slice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsBoolSlice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "BOOL",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 1)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsBoolSlice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsBytesSlice_Success(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "BYTES",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	data, err := result.AsByteSlice("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if data == nil {
		t.Error("Expected data, got nil")
	}
}

func TestInferResult_AsSlice_OutputNotFound(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:       "output1",
				Datatype:   "FP32",
				Shape:      []int64{1, 1},
				Parameters: nil,
				Contents:   nil,
			},
		},
		RawOutputContents: [][]byte{[]byte("test")},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	_, err = result.AsFloat32Slice("output0")
	if err == nil {
		t.Error("Expected error, got nil")
	}
	if err.Error() != "output output0 not found" {
		t.Errorf("Expected error 'output output0 not found', got %v", err)
	}
}

func TestInferResult_GetOutput_Found(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output0",
				Datatype: "FP32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	output, err := result.GetOutput("output0")
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	if output.GetName() != "output0" {
		t.Errorf("Expected output name 'output0', got '%s'", output.GetName())
	}
}

func TestInferResult_GetOutput_NotFound(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:       "output1",
				Datatype:   "FP32",
				Shape:      []int64{1, 1},
				Parameters: nil,
				Contents:   nil,
			},
		},
		RawOutputContents: [][]byte{[]byte("test")},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	_, err = result.GetOutput("output0")
	if err == nil {
		t.Error("Expected error, got nil")
	}
	if err.Error() != "output output0 not found" {
		t.Errorf("Expected error 'output output0 not found', got %v", err)
	}
}

func TestInferResult_AsSlice_MissingBufferMapEntry(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "test_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{
				Name:     "output1",
				Datatype: "FP32",
				Shape:    []int64{2, 2},
			},
		},
		RawOutputContents: [][]byte{make([]byte, 16)},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, true)
	if err != nil {
		t.Errorf("Expected no error, got %v", err)
	}
	result := resultInterface.(*InferResult)

	_, err = result.AsFloat32Slice("output0")
	if err == nil {
		t.Error("Expected error, got nil")
	}
	if err.Error() != "output output0 not found" {
		t.Errorf("Expected error 'output output0 not found', got %v", err)
	}
}

func TestInferResult_MultiOutputFloat32Slice_DoesNotBleedAcrossOutputs(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	encodeFloat32s := func(vals ...float32) []byte {
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], math.Float32bits(v))
		}
		return buf
	}

	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "level1_ranking",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{Name: "output__0", Datatype: "FP32", Shape: []int64{2, 1}},
			{Name: "ad_scores", Datatype: "FP32", Shape: []int64{2, 1}},
			{Name: "ctr_prediction", Datatype: "FP32", Shape: []int64{2, 1}},
			{Name: "cr_prediction", Datatype: "FP32", Shape: []int64{2, 1}},
		},
		RawOutputContents: [][]byte{
			encodeFloat32s(0.1, 0.2),
			encodeFloat32s(0.3, 0.4),
			encodeFloat32s(0.5, 0.6),
			encodeFloat32s(0.7, 0.8),
		},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	resultInterface, err := NewInferResult(mockResponseWrapper, false)
	if err != nil {
		t.Fatalf("Expected no error, got %v", err)
	}

	expected := map[string][]float32{
		"output__0":      {0.1, 0.2},
		"ad_scores":      {0.3, 0.4},
		"ctr_prediction": {0.5, 0.6},
		"cr_prediction":  {0.7, 0.8},
	}

	for name, want := range expected {
		got, err := resultInterface.AsFloat32Slice(name)
		if err != nil {
			t.Fatalf("AsFloat32Slice(%s) unexpected error: %v", name, err)
		}
		if len(got) != len(want) {
			t.Fatalf("AsFloat32Slice(%s) len = %d, want %d (%v)", name, len(got), len(want), got)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("AsFloat32Slice(%s)[%d] = %v, want %v", name, i, got[i], want[i])
			}
		}
	}
}

func TestInferResult_EmptyOutputInt32Slice_HandlesEmptyRawContentsWithoutPanic(t *testing.T) {
	cases := []struct {
		name              string
		rawOutputContents [][]byte
	}{
		{
			name:              "empty byte slice in RawOutputContents",
			rawOutputContents: [][]byte{{}},
		},
		{
			name:              "nil RawOutputContents",
			rawOutputContents: nil,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mockController := gomock.NewController(t)
			defer mockController.Finish()

			mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)
			response := &grpc_generated_v2.ModelInferResponse{
				ModelName:    "level2_slots",
				ModelVersion: "1",
				Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
					{Name: "applied_slots", Datatype: "INT32", Shape: []int64{0}},
				},
				RawOutputContents: tc.rawOutputContents,
			}

			mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

			resultInterface, err := NewInferResult(mockResponseWrapper, false)
			if err != nil {
				t.Fatalf("Expected no error, got %v", err)
			}

			got, err := resultInterface.AsInt32Slice("applied_slots")
			if err != nil {
				t.Fatalf("AsInt32Slice unexpected error: %v", err)
			}
			if len(got) != 0 {
				t.Errorf("Expected empty slice, got %v", got)
			}
		})
	}
}

func TestInferResult_MultiOutputMixedDtypeAlignment(t *testing.T) {
	mockController := gomock.NewController(t)
	defer mockController.Finish()

	mockResponseWrapper := mocks.NewMockResponseWrapper(mockController)

	fp32Buf := make([]byte, 8)
	binary.LittleEndian.PutUint32(fp32Buf[0:4], math.Float32bits(1.25))
	binary.LittleEndian.PutUint32(fp32Buf[4:8], math.Float32bits(2.5))

	// A 1-byte BOOL output followed by a 4-byte aligned FP32 output.
	// Concatenating into a single buffer would misalign FP32 at offset 1 (failing checkptr under -race).
	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "mixed_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{Name: "flag", Datatype: "BOOL", Shape: []int64{1}},
			{Name: "scores", Datatype: "FP32", Shape: []int64{2}},
		},
		RawOutputContents: [][]byte{
			{1},
			fp32Buf,
		},
	}

	mockResponseWrapper.EXPECT().GetResponse().Return(response).Times(1)

	result, err := NewInferResult(mockResponseWrapper, false)
	if err != nil {
		t.Fatalf("Expected no error, got %v", err)
	}

	flags, err := result.AsBoolSlice("flag")
	if err != nil || len(flags) != 1 || !flags[0] {
		t.Fatalf("AsBoolSlice(flag) = %v, %v; want [true], nil", flags, err)
	}

	scores, err := result.AsFloat32Slice("scores")
	if err != nil || len(scores) != 2 || scores[0] != 1.25 || scores[1] != 2.5 {
		t.Fatalf("AsFloat32Slice(scores) = %v, %v; want [1.25 2.5], nil", scores, err)
	}
}

func BenchmarkNewInferResult_MultiOutput(b *testing.B) {
	raw1 := make([]byte, 32*1024)
	raw2 := make([]byte, 32*1024)
	raw3 := make([]byte, 32*1024)
	response := &grpc_generated_v2.ModelInferResponse{
		ModelName:    "bench_model",
		ModelVersion: "1",
		Outputs: []*grpc_generated_v2.ModelInferResponse_InferOutputTensor{
			{Name: "out0", Datatype: "FP32", Shape: []int64{8192}},
			{Name: "out1", Datatype: "FP32", Shape: []int64{8192}},
			{Name: "out2", Datatype: "FP32", Shape: []int64{8192}},
		},
		RawOutputContents: [][]byte{raw1, raw2, raw3},
	}
	wrapper := NewResponseWrapper(response)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res, err := NewInferResult(wrapper, false)
		if err != nil {
			b.Fatal(err)
		}
		_, err = res.AsFloat32Slice("out1")
		if err != nil {
			b.Fatal(err)
		}
	}
}
