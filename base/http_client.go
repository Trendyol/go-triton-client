package base

import (
	"bytes"
	"context"
	"crypto/tls"
	"fmt"
	"net/http"
	"strings"
	"time"
)

type HttpClient interface {
	// Get sends a GET request to the specified requestURI with the provided headers and query parameters.
	// Returns the HTTP response and any error encountered.
	Get(baseURL, requestURI string, headers map[string]string, queryParams map[string]string) (*http.Response, error)
	// Post sends a POST request to the specified requestURI with the provided headers, query parameters, and request body.
	// Returns the HTTP response and any error encountered.
	Post(baseURL, requestURI string, requestBody string, headers map[string]string, queryParams map[string]string) (*http.Response, error)
	// PostWithBytes sends a POST request to the specified requestURI with the provided headers, query parameters, and request body as bytes.
	// Returns the HTTP response and any error encountered.
	PostWithBytes(baseURL, requestURI string, requestBody []byte, headers, queryParams map[string]string) (*http.Response, error)
	Do(request *http.Request) (*http.Response, error)
}

// ContextHttpClient is an optional extension of HttpClient that supports context propagation.
type ContextHttpClient interface {
	HttpClient
	GetWithContext(ctx context.Context, baseURL, requestURI string, headers map[string]string, queryParams map[string]string) (*http.Response, error)
	PostWithContext(ctx context.Context, baseURL, requestURI string, requestBody string, headers map[string]string, queryParams map[string]string) (*http.Response, error)
	PostWithBytesContext(ctx context.Context, baseURL, requestURI string, requestBody []byte, headers, queryParams map[string]string) (*http.Response, error)
}

type httpClient struct {
	client *http.Client
}

func NewHttpClient(connectionTimeout float64, insecure bool, client *http.Client) HttpClient {
	if client == nil {
		transport := http.DefaultTransport.(*http.Transport).Clone()
		transport.TLSClientConfig = &tls.Config{InsecureSkipVerify: insecure}
		transport.MaxIdleConns = 100
		transport.MaxIdleConnsPerHost = 100
		client = &http.Client{
			Timeout:   time.Duration(connectionTimeout * float64(time.Millisecond)),
			Transport: transport,
		}
	}
	return &httpClient{client: client}
}

func (h *httpClient) Get(baseURL, requestURI string, headers map[string]string, queryParams map[string]string) (*http.Response, error) {
	return h.GetWithContext(context.Background(), baseURL, requestURI, headers, queryParams)
}

func (h *httpClient) GetWithContext(ctx context.Context, baseURL, requestURI string, headers map[string]string, queryParams map[string]string) (*http.Response, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("%s/%s", baseURL, requestURI), nil)
	if err != nil {
		return nil, err
	}

	h.addHeaders(req, headers)
	h.addQueryParameters(req, queryParams)

	return h.client.Do(req)
}

func (h *httpClient) Post(baseURL, requestURI string, requestBody string, headers map[string]string, queryParams map[string]string) (*http.Response, error) {
	return h.PostWithContext(context.Background(), baseURL, requestURI, requestBody, headers, queryParams)
}

func (h *httpClient) PostWithContext(ctx context.Context, baseURL, requestURI string, requestBody string, headers map[string]string, queryParams map[string]string) (*http.Response, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("%s/%s", baseURL, requestURI), strings.NewReader(requestBody))
	if err != nil {
		return nil, err
	}

	h.addHeaders(req, headers)
	h.addQueryParameters(req, queryParams)

	return h.client.Do(req)
}

func (h *httpClient) PostWithBytes(baseURL, requestURI string, requestBody []byte, headers, queryParams map[string]string) (*http.Response, error) {
	return h.PostWithBytesContext(context.Background(), baseURL, requestURI, requestBody, headers, queryParams)
}

func (h *httpClient) PostWithBytesContext(ctx context.Context, baseURL, requestURI string, requestBody []byte, headers, queryParams map[string]string) (*http.Response, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("%s/%s", baseURL, requestURI), bytes.NewReader(requestBody))
	if err != nil {
		return nil, err
	}

	h.addHeaders(req, headers)
	h.addQueryParameters(req, queryParams)

	return h.client.Do(req)
}

func (h *httpClient) Do(request *http.Request) (*http.Response, error) {
	return h.client.Do(request)
}

// addHeaders adds the provided headers to the given HTTP request.
func (h *httpClient) addHeaders(req *http.Request, headers map[string]string) {
	for key, value := range headers {
		req.Header.Add(key, value)
	}
}

// addQueryParameters adds the provided query parameters to the given HTTP request.
func (h *httpClient) addQueryParameters(req *http.Request, queryParams map[string]string) {
	if len(queryParams) == 0 {
		return
	}
	q := req.URL.Query()
	for key, value := range queryParams {
		q.Add(key, value)
	}
	req.URL.RawQuery = q.Encode()
}
