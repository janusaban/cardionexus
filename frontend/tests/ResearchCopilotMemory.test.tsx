// @vitest-environment jsdom

import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import ResearchCopilot from "../src/ResearchCopilot";

function reply(answer: string) {
  return {
    ok: true,
    json: async () => ({
      answer,
      model: "qwen3:4b-instruct",
      tool_calls: [],
    }),
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("Research Copilot conversation memory", () => {
  it("sends completed turns and resets context after clearing", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(reply("Which models would you like to compare?"))
      .mockResolvedValueOnce(reply("CNN and XGBoost comparison."))
      .mockResolvedValueOnce(reply("Which model?"));

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    const input = screen.getByRole("textbox", {
      name: "Research question",
    });

    await user.type(input, "Which one is better?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText("Which models would you like to compare?");

    expect(
      JSON.parse(String(fetchMock.mock.calls[0][1].body)),
    ).toEqual({
      question: "Which one is better?",
    });

    await user.type(input, "CNN and XGBoost Stage 3.");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText("CNN and XGBoost comparison.");

    expect(
      JSON.parse(String(fetchMock.mock.calls[1][1].body)),
    ).toEqual({
      question: "CNN and XGBoost Stage 3.",
      history: [
        {
          role: "user",
          content: "Which one is better?",
        },
        {
          role: "assistant",
          content: "Which models would you like to compare?",
        },
      ],
    });

    await user.click(
      screen.getByRole("button", { name: "Clear conversation" }),
    );

    await user.type(input, "What about accuracy?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText("Which model?");

    expect(
      JSON.parse(String(fetchMock.mock.calls[2][1].body)),
    ).toEqual({
      question: "What about accuracy?",
    });
  });
});
