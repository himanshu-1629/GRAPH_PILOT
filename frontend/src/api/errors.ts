import type { ApiErrorDetail, ApiErrorResponse } from "./schema";

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly details: ApiErrorDetail[];
  public readonly isNetworkError: boolean;

  constructor(
    message: string,
    options: {
      status?: number;
      code?: string;
      details?: ApiErrorDetail[];
      isNetworkError?: boolean;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status ?? 0;
    this.code = options.code ?? "unknown_error";
    this.details = options.details ?? [];
    this.isNetworkError = options.isNetworkError ?? false;
  }

  static fromResponse(status: number, body: Partial<ApiErrorResponse> | null): ApiClientError {
    const message =
      body?.message ||
      (status === 503
        ? "Service is temporarily unavailable."
        : `Request failed with HTTP ${status}.`);
    return new ApiClientError(message, {
      status,
      code: body?.error_code ?? `http_${status}`,
      details: body?.details ?? [],
      isNetworkError: false,
    });
  }
}
