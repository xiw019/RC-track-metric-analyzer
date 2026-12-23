export class ApiError extends Error {
  readonly response: Response;

  constructor(message: string, response: Response) {
    super(message);
    this.response = response;
  }
}

export async function apiResponse(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch("/api" + path, {
    ...init,
    headers: {
      ...(init?.body && !(init.body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : {}),
      ...init?.headers,
    },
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

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  return (await apiResponse(path, init)).json();
}
