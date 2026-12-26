export function resolveApiBaseUrl(
  production: boolean,
  baseUrl?: string,
  legacyUrl?: string,
): string {
  return (
    baseUrl ??
    legacyUrl ??
    (production ? "" : "http://127.0.0.1:8000")
  );
}

export const API_BASE_URL = resolveApiBaseUrl(
  import.meta.env.PROD,
  import.meta.env.VITE_API_BASE_URL,
  import.meta.env.VITE_API_URL,
);
