package http

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"encoding/json"
	"fmt"
	"github.com/Trendyol/go-triton-client/base"
	"github.com/Trendyol/go-triton-client/options"
	"net/http"
	"net/url"
	"strconv"
)

// RequestWrapper is a struct that encapsulates all necessary data to create and manage an HTTP request for a model inference.
// It includes model details, inputs, outputs, request-specific configurations, and parameters.
type RequestWrapper struct {
	BaseURL      string
	ModelName    string
	ModelVersion string
	Inputs       []base.InferInput
	Outputs      []base.InferOutput
	Options      *options.InferOptions
}

// NewRequestWrapper initializes and returns a new RequestWrapper instance
// with the provided base URL, model details, inputs, outputs, and other configurations.
func NewRequestWrapper(
	baseURL, modelName, modelVersion string,
	inputs []base.InferInput,
	outputs []base.InferOutput,
	opts *options.InferOptions,
) *RequestWrapper {
	if opts == nil {
		opts = &options.InferOptions{}
	}

	return &RequestWrapper{
		BaseURL:      baseURL,
		ModelName:    modelName,
		ModelVersion: modelVersion,
		Inputs:       inputs,
		Outputs:      outputs,
		Options:      opts,
	}
}

// PrepareRequest prepares the HTTP request for model inference.
// It serializes the inference request body, sets appropriate headers, and constructs the request URI based on model name and version.
func (w *RequestWrapper) PrepareRequest() (*http.Request, error) {
	requestBody, jsonSize, err := w.getInferenceRequest()
	if err != nil {
		return nil, err
	}

	headers := w.prepareHeaders(jsonSize)

	if encoding, ok := headers["Content-Encoding"]; ok {
		requestBody, err = compressBody(requestBody, encoding)
		if err != nil {
			return nil, err
		}
	}

	escapedModelName := url.PathEscape(w.ModelName)
	requestURI := fmt.Sprintf("%s/v2/models/%s/infer", w.BaseURL, escapedModelName)
	if w.ModelVersion != "" {
		requestURI = fmt.Sprintf("%s/v2/models/%s/versions/%s/infer", w.BaseURL, escapedModelName, url.PathEscape(w.ModelVersion))
	}

	req, err := http.NewRequest(http.MethodPost, requestURI, bytes.NewReader(requestBody))
	if err != nil {
		return nil, err
	}

	for key, value := range w.Options.Headers {
		req.Header.Set(key, value)
	}
	for key, value := range headers {
		req.Header.Set(key, value)
	}

	if len(w.Options.QueryParams) > 0 {
		q := req.URL.Query()
		for key, value := range w.Options.QueryParams {
			q.Add(key, value)
		}
		req.URL.RawQuery = q.Encode()
	}

	return req, nil
}

func compressBody(data []byte, algorithm string) ([]byte, error) {
	var buf bytes.Buffer
	switch algorithm {
	case "gzip":
		gw := gzip.NewWriter(&buf)
		if _, err := gw.Write(data); err != nil {
			_ = gw.Close()
			return nil, err
		}
		if err := gw.Close(); err != nil {
			return nil, err
		}
		return buf.Bytes(), nil
	case "deflate":
		zw := zlib.NewWriter(&buf)
		if _, err := zw.Write(data); err != nil {
			_ = zw.Close()
			return nil, err
		}
		if err := zw.Close(); err != nil {
			return nil, err
		}
		return buf.Bytes(), nil
	default:
		return data, nil
	}
}

// getInferenceRequest constructs the inference request payload, serializes it to JSON,
// and appends any binary data associated with the input tensors to the request body.
func (w *RequestWrapper) getInferenceRequest() ([]byte, *int, error) {
	inferRequest := make(map[string]any)
	parameters := make(map[string]any)

	if w.Options.RequestID != nil && *w.Options.RequestID != "" {
		inferRequest["id"] = *w.Options.RequestID
	}
	w.addSequenceParameters(parameters)
	w.addPriorityAndTimeout(parameters)

	inputTensors := w.convertInputsToTensors()
	inferRequest["inputs"] = inputTensors

	if len(w.Outputs) > 0 {
		outputTensors := w.convertOutputsToTensors()
		inferRequest["outputs"] = outputTensors
	} else {
		parameters["binary_data_output"] = true
	}

	if err := w.addCustomParameters(parameters); err != nil {
		return nil, nil, err
	}

	if len(parameters) > 0 {
		inferRequest["parameters"] = parameters
	}

	requestJSON, err := json.Marshal(inferRequest)
	if err != nil {
		return nil, nil, err
	}
	jsonSize := len(requestJSON)

	totalRawLen := 0
	for _, inputTensor := range w.Inputs {
		totalRawLen += len(inputTensor.GetRawData())
	}
	if totalRawLen == 0 {
		return requestJSON, nil, nil
	}

	var requestBody bytes.Buffer
	requestBody.Grow(jsonSize + totalRawLen)
	requestBody.Write(requestJSON)

	for _, inputTensor := range w.Inputs {
		if rawData := inputTensor.GetRawData(); len(rawData) > 0 {
			requestBody.Write(rawData)
		}
	}

	return requestBody.Bytes(), &jsonSize, nil
}

// prepareHeaders prepares the HTTP headers based on request and response compression algorithms,
// and includes the length of the JSON portion of the request if applicable.
func (w *RequestWrapper) prepareHeaders(jsonSize *int) map[string]string {
	headers := make(map[string]string)
	if w.Options.RequestCompressionAlgorithm != nil && *w.Options.RequestCompressionAlgorithm != "" {
		switch *w.Options.RequestCompressionAlgorithm {
		case "gzip":
			headers["Content-Encoding"] = "gzip"
		case "deflate":
			headers["Content-Encoding"] = "deflate"
		}
	}

	if w.Options.ResponseCompressionAlgorithm != nil && *w.Options.ResponseCompressionAlgorithm != "" {
		headers["Accept-Encoding"] = *w.Options.ResponseCompressionAlgorithm
	}

	if jsonSize != nil {
		headers["Inference-Header-Content-Length"] = strconv.Itoa(*jsonSize)
	}

	return headers
}

// addSequenceParameters adds sequence-related parameters to the inference request if sequence details (ID, start, end) are provided.
func (w *RequestWrapper) addSequenceParameters(parameters map[string]any) {
	if w.Options.SequenceID != nil {
		parameters["sequence_id"] = *w.Options.SequenceID
		if w.Options.SequenceStart != nil {
			parameters["sequence_start"] = *w.Options.SequenceStart
		}
		if w.Options.SequenceEnd != nil {
			parameters["sequence_end"] = *w.Options.SequenceEnd
		}
	}
}

// addPriorityAndTimeout adds priority and timeout parameters to the inference request if specified.
func (w *RequestWrapper) addPriorityAndTimeout(parameters map[string]any) {
	if w.Options.Priority != nil {
		parameters["priority"] = *w.Options.Priority
	}
	if w.Options.Timeout != nil {
		parameters["timeout"] = *w.Options.Timeout
	}
}

// addCustomParameters adds any custom parameters to the inference request,
// ensuring that no reserved parameters are overwritten, and returns an error if any reserved parameters are used.
func (w *RequestWrapper) addCustomParameters(parameters map[string]any) error {
	for key, value := range w.Options.Parameters {
		switch key {
		case "sequence_id", "sequence_start", "sequence_end", "priority", "binary_data_output":
			return fmt.Errorf("parameter %q is a reserved parameter and cannot be specified", key)
		default:
			parameters[key] = value
		}
	}
	return nil
}

// convertInputsToTensors converts the input base.InferInput instances to a format suitable for the inference request payload.
func (w *RequestWrapper) convertInputsToTensors() []map[string]any {
	inputTensors := make([]map[string]any, len(w.Inputs))
	for i, input := range w.Inputs {
		inputTensors[i] = input.GetTensor().(map[string]any)
	}
	return inputTensors
}

// convertOutputsToTensors converts the output base.InferOutput instances to a format suitable for the inference request payload.
func (w *RequestWrapper) convertOutputsToTensors() []map[string]any {
	outputTensors := make([]map[string]any, len(w.Outputs))
	for i, output := range w.Outputs {
		outputTensors[i] = output.GetTensor().(map[string]any)
	}
	return outputTensors
}
