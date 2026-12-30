export function jsonRequest(method: string, body: unknown, signal?: AbortSignal): RequestInit {
  const init: RequestInit = {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  };
  // Preserve whether the caller supplied a signal argument, even if undefined.
  if (arguments.length > 2) init.signal = signal;
  return init;
}
