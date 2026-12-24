export class ApiError extends Error {
  readonly response: Response;

  constructor(message: string, response: Response) {
    super(message);
    this.response = response;
  }
}

export type ApiRequest = Omit<RequestInit, "body"> & { body?: object };

export async function apiResponse(path: string, { body, ...init }: ApiRequest = {}): Promise<Response> {
  const json = body !== undefined && !(body instanceof FormData);
  const response = await fetch("/api" + path, {
    ...init,
    body: json ? JSON.stringify(body) : body,
    headers: { ...(json && { "Content-Type": "application/json" }), ...init.headers },
  });
  if (!response.ok) {
    const data = await response
      .json()
      .catch(() => ({ detail: response.statusText }));
    throw new ApiError(
      typeof data.detail === "string"
        ? data.detail
        : "Check the entered values.",
      response,
    );
  }
  return response;
}

export async function api<T>(path: string, init?: ApiRequest): Promise<T> {
  return (await apiResponse(path, init)).json();
}
