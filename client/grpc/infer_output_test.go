package grpc

import (
	"fmt"
	"github.com/Trendyol/go-triton-client/base"
	"github.com/Trendyol/go-triton-client/client/grpc/grpc_generated_v2"
	"io"
	"os"
	"reflect"
	"strings"
	"testing"
)

func TestNewInferOutput(t *testing.T) {
	name := "output0"
	parameters := map[string]any{"param1": "value1"}
	output := NewInferOutput(name, parameters)
	if output.GetName() != name {
		t.Errorf("Expected Name %s, got %s", name, output.GetName())
	}
	if !reflect.DeepEqual(output.GetParameters(), parameters) {
		t.Errorf("Expected Parameters %v, got %v", parameters, output.GetParameters())
	}
}

func TestNewInferOutput_NilParameters(t *testing.T) {
	name := "output0"
	output := NewInferOutput(name, nil)
	if output.GetParameters() == nil {
		t.Errorf("Expected Parameters to be initialized, got nil")
	}
}

func TestInferOutput_GetTensor(t *testing.T) {
	name := "output0"
	parameters := map[string]any{
		"param1":      "value1",
		"param2":      42,
		"binary_data": true,
	}
	output := &InferOutput{
		BaseInferOutput: &base.BaseInferOutput{
			Name:       name,
			Parameters: parameters,
		},
	}
	tensor := output.GetTensor().(*grpc_generated_v2.ModelInferRequest_InferRequestedOutputTensor)
	if tensor.Name != name {
		t.Errorf("Expected Name %s, got %s", name, tensor.Name)
	}
	expectedParameters := map[string]*grpc_generated_v2.InferParameter{
		"param1": {
			ParameterChoice: &grpc_generated_v2.InferParameter_StringParam{
				StringParam: "value1",
			},
		},
		"param2": {
			ParameterChoice: &grpc_generated_v2.InferParameter_Int64Param{
				Int64Param: 42,
			},
		},
	}
	if !reflect.DeepEqual(tensor.Parameters, expectedParameters) {
		t.Errorf("Expected Parameters %v, got %v", expectedParameters, tensor.Parameters)
	}
}

func TestInferOutput_GetTensor_UnsupportedParameterType(t *testing.T) {
	name := "output0"
	parameters := map[string]any{
		"param1": []int{1, 2, 3},
	}
	output := &InferOutput{
		BaseInferOutput: &base.BaseInferOutput{
			Name:       name,
			Parameters: parameters,
		},
	}
	oldStdout := os.Stdout
	r, w, _ := os.Pipe()
	os.Stdout = w
	tensor := output.GetTensor().(*grpc_generated_v2.ModelInferRequest_InferRequestedOutputTensor)
	if len(tensor.Parameters) != 0 {
		t.Errorf("Expected no parameters due to unsupported type, got %v", tensor.Parameters)
	}
	w.Close()
	out, _ := io.ReadAll(r)
	os.Stdout = oldStdout
	expectedOutput := fmt.Sprintf("unsupported parameter type: %T for key %s", []int{1, 2, 3}, "param1")
	if !strings.Contains(string(out), expectedOutput) {
		t.Errorf("Expected output %q, got %q", expectedOutput, string(out))
	}
}

func TestInferOutput_GetTensor_AllSupportedParameterTypes(t *testing.T) {
	output := NewInferOutput("output0", map[string]any{
		"bool_param":   true,
		"int_param":    1,
		"int64_param":  int64(2),
		"uint64_param": uint64(3),
		"double_param": 4.5,
		"string_param": "abc",
		"binary_data":  true,
	})
	tensor := output.GetTensor().(*grpc_generated_v2.ModelInferRequest_InferRequestedOutputTensor)
	if len(tensor.Parameters) != 6 {
		t.Fatalf("Expected 6 parameters, got %d", len(tensor.Parameters))
	}
	if !tensor.Parameters["bool_param"].GetBoolParam() {
		t.Error("Expected bool_param true")
	}
	if tensor.Parameters["int_param"].GetInt64Param() != 1 {
		t.Error("Expected int_param 1")
	}
	if tensor.Parameters["int64_param"].GetInt64Param() != 2 {
		t.Error("Expected int64_param 2")
	}
	if tensor.Parameters["uint64_param"].GetUint64Param() != 3 {
		t.Error("Expected uint64_param 3")
	}
	if tensor.Parameters["double_param"].GetDoubleParam() != 4.5 {
		t.Error("Expected double_param 4.5")
	}
	if tensor.Parameters["string_param"].GetStringParam() != "abc" {
		t.Error("Expected string_param abc")
	}
}
