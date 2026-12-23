// Calls to the timer's server (docs/design/timer-app.md, "HTTP API").

export class ApiError extends Error {
  /** The server's own words, when it gave any. */
  said: string | null = null;
}

export async function api<T = unknown>(method: string, path: string, body?: unknown): Promise<T> {
  const opts: RequestInit = { method };
  if (body !== undefined) {
    opts.headers = { 'Content-Type': 'application/json' };
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = new ApiError(`${method} ${path}: ${res.status}`);
    err.said = await res.json().then((r) => r?.error ?? null, () => null);
    throw err;
  }
  const text = await res.text();
  return (text ? JSON.parse(text) : null) as T;
}
