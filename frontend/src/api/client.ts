import { ApiClientError } from "./errors";
import type {
  ApiHealthResponse,
  ApiMetadataResponse,
  ExactMaxCutResponse,
  Gate6BenchmarkSummaryResponse,
  GraphGenerateRequest,
  GraphInput,
  GraphRecordResponse,
  GraphTemplateListResponse,
  GraphValidateResponse,
  NoiseCompareRequest,
  NoiseCompareResponse,
  NoiseProfilesListResponse,
  QaoaOptimizeRequest,
  QaoaOptimizeResponse,
  RankCandidatesRequest,
  RankCandidatesResponse,
} from "./schema";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers: {
        Accept: "application/json",
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers ?? {}),
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiClientError(
      `Cannot connect to GraphPilot backend at ${API_BASE_URL}. Ensure Uvicorn is running.`,
      { code: "network_error", isNetworkError: true },
    );
  }

  let data: unknown = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  }

  if (!response.ok) {
    throw ApiClientError.fromResponse(
      response.status,
      typeof data === "object" && data !== null ? (data as Record<string, unknown>) : null,
    );
  }
  return data as T;
}

export const api = {
  getHealth: (signal?: AbortSignal) =>
    requestJson<ApiHealthResponse>("/health", { signal }),

  getMeta: (signal?: AbortSignal) =>
    requestJson<ApiMetadataResponse>("/api/v1/meta", { signal }),

  getTemplates: (signal?: AbortSignal) =>
    requestJson<GraphTemplateListResponse>("/api/v1/graphs/templates", { signal }),

  generateGraph: (body: GraphGenerateRequest, signal?: AbortSignal) =>
    requestJson<GraphRecordResponse>("/api/v1/graphs/generate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),

  validateGraph: (body: GraphInput, signal?: AbortSignal) =>
    requestJson<GraphValidateResponse>("/api/v1/graphs/validate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),

  solveExactMaxCut: (body: GraphInput, signal?: AbortSignal) =>
    requestJson<ExactMaxCutResponse>("/api/v1/maxcut/exact", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),

  optimizeQaoa: (body: QaoaOptimizeRequest, signal?: AbortSignal) =>
    requestJson<QaoaOptimizeResponse>("/api/v1/qaoa/optimize", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),

  rankCandidates: (body: RankCandidatesRequest, signal?: AbortSignal) =>
    requestJson<RankCandidatesResponse>("/api/v1/ml/rank-candidates", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),

  getGate6Summary: (signal?: AbortSignal) =>
    requestJson<Gate6BenchmarkSummaryResponse>("/api/v1/benchmarks/gate6/summary", {
      signal,
    }),

  getNoiseProfiles: (signal?: AbortSignal) =>
    requestJson<NoiseProfilesListResponse>("/api/v1/noise/profiles", { signal }),

  compareNoise: (body: NoiseCompareRequest, signal?: AbortSignal) =>
    requestJson<NoiseCompareResponse>("/api/v1/noise/compare", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
};
