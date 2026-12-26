import { describe, expect, it } from "vitest";
import { resolveApiBaseUrl } from "../src/apiConfig";

describe("API base URL configuration", () => {
  it("uses same-origin routing in production", () => {
    expect(resolveApiBaseUrl(true)).toBe("");
  });

  it("uses localhost in development", () => {
    expect(resolveApiBaseUrl(false)).toBe(
      "http://127.0.0.1:8000"
    );
  });

  it("supports an explicit API endpoint", () => {
    expect(
      resolveApiBaseUrl(true, "https://api.example.com")
    ).toBe("https://api.example.com");
  });

  it("supports the legacy API environment variable", () => {
    expect(
      resolveApiBaseUrl(true, undefined, "https://legacy.example.com")
    ).toBe("https://legacy.example.com");
  });

  it("prioritizes the new API configuration", () => {
    expect(
      resolveApiBaseUrl(
        true,
        "https://api.example.com",
        "https://legacy.example.com"
      )
    ).toBe("https://api.example.com");
  });

  it("preserves an explicit same-origin configuration", () => {
    expect(
      resolveApiBaseUrl(false, "")
    ).toBe("");
  });
});
