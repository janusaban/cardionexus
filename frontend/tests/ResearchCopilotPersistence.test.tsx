// @vitest-environment jsdom

import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import "@testing-library/jest-dom/vitest";

import ResearchCopilot from "../src/ResearchCopilot";

import {
  readCredentials,
  storeCredentials,
} from "../src/conversationClient";


const credentials = {
  conversation_id: "test-conversation",
  access_token: "test-access-token",
};


function reply(data: unknown, status = 200) {

  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => data,
  };

}


function agentReply(
  answer: string,
  nextPosition: number
) {

  return reply({
    answer,
    model: "qwen3:4b-instruct",
    tool_calls: [],
    next_position: nextPosition,
  });

}


function savedHistory() {

  return reply({
    conversation_id: credentials.conversation_id,
    next_position: 2,
    messages: [
      {
        position: 0,
        role: "user",
        content: "What is macro F1?",
        created_at: "2026-12-26T00:00:00Z",
      },
      {
        position: 1,
        role: "assistant",
        content: "Macro F1 averages all class F1 scores.",
        created_at: "2026-12-26T00:00:01Z",
      },
    ],
  });

}


beforeEach(() => {
  window.localStorage.clear();
});


afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});


describe("Research Copilot persistence", () => {

  it("creates a conversation and persists subsequent turns", async () => {

    const fetchMock = vi.fn()
      .mockResolvedValueOnce(reply(credentials, 201))
      .mockResolvedValueOnce(agentReply("First answer", 2))
      .mockResolvedValueOnce(agentReply("Second answer", 4));

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent />);

    const input = screen.getByRole("textbox", {
      name: "Research question",
    });

    await user.type(input, "First question");

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    await screen.findByText("First answer");

    expect(readCredentials()).toEqual(credentials);

    expect(fetchMock.mock.calls[0][0]).toContain(
      "/api/agent/conversations"
    );

    expect(fetchMock.mock.calls[0][1].method).toBe("POST");

    expect(
      JSON.parse(fetchMock.mock.calls[1][1].body)
    ).toEqual({
      question: "First question",
      expected_next_position: 0,
    });

    await user.type(input, "Second question");

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    await screen.findByText("Second answer");

    expect(
      JSON.parse(fetchMock.mock.calls[2][1].body)
    ).toEqual({
      question: "Second question",
      expected_next_position: 2,
    });

    expect(fetchMock.mock.calls[2][1].headers).toEqual(
      expect.objectContaining({
        "X-Conversation-Token": credentials.access_token,
      })
    );

    expect(fetchMock).toHaveBeenCalledTimes(3);

  });


  it("restores saved conversation history", async () => {

    storeCredentials(credentials);

    const fetchMock = vi.fn()
      .mockResolvedValueOnce(savedHistory());

    vi.stubGlobal("fetch", fetchMock);

    render(<ResearchCopilot persistent />);

    expect(
      await screen.findByText(
        "Macro F1 averages all class F1 scores."
      )
    ).toBeInTheDocument();

    expect(
      screen.getByText("What is macro F1?")
    ).toBeInTheDocument();

    expect(
      screen.getByText(/Saved answer/)
    ).toBeInTheDocument();

    expect(
      screen.queryByText(/Retrieved evidence/)
    ).not.toBeInTheDocument();

    expect(fetchMock.mock.calls[0][1].method).toBe("GET");

  });


  it("continues a restored conversation", async () => {

    storeCredentials(credentials);

    const fetchMock = vi.fn()
      .mockResolvedValueOnce(savedHistory())
      .mockResolvedValueOnce(agentReply("Follow-up answer", 4));

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent />);

    await screen.findByText(
      "Macro F1 averages all class F1 scores."
    );

    await user.type(
      screen.getByRole("textbox", {
        name: "Research question",
      }),
      "Explain it further."
    );

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    await screen.findByText("Follow-up answer");

    expect(
      JSON.parse(fetchMock.mock.calls[1][1].body)
    ).toEqual({
      question: "Explain it further.",
      expected_next_position: 2,
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);

  });


  it("deletes a saved conversation after confirmation", async () => {

    storeCredentials(credentials);

    const confirm = vi.spyOn(window, "confirm")
      .mockReturnValueOnce(false)
      .mockReturnValueOnce(true);

    const fetchMock = vi.fn()
      .mockResolvedValueOnce(savedHistory())
      .mockResolvedValueOnce(reply(null, 204));

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent />);

    await screen.findByText(
      "Macro F1 averages all class F1 scores."
    );

    const button = screen.getByRole("button", {
      name: "Clear conversation",
    });

    await user.click(button);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(readCredentials()).toEqual(credentials);

    await user.click(button);

    await waitFor(() => {
      expect(readCredentials()).toBeNull();

      expect(
        screen.queryByText(
          "Macro F1 averages all class F1 scores."
        )
      ).not.toBeInTheDocument();
    });

    expect(confirm).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[1][1].method).toBe("DELETE");

  });


  it("rejects stale conversation requests without losing credentials", async () => {

    const fetchMock = vi.fn()
      .mockResolvedValueOnce(reply(credentials, 201))
      .mockResolvedValueOnce(
        reply({ detail: "Conversation changed." }, 409)
      );

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent />);

    await user.type(
      screen.getByRole("textbox", {
        name: "Research question",
      }),
      "Compare them."
    );

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    expect(
      await screen.findByText("Conversation changed.")
    ).toBeInTheDocument();

    expect(
      screen.getByText(/Refresh the page/)
    ).toBeInTheDocument();

    expect(
      screen.getByRole("textbox", {
        name: "Research question",
      })
    ).toBeDisabled();

    expect(readCredentials()).toEqual(credentials);

  });


  it("retains credentials when restoration fails temporarily", async () => {

    storeCredentials(credentials);

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        reply({
          detail: "Conversation storage is unavailable.",
        }, 503)
      )
    );

    render(<ResearchCopilot persistent />);

    expect(
      await screen.findByText(/Unable to restore/)
    ).toBeInTheDocument();

    expect(readCredentials()).toEqual(credentials);

    expect(
      screen.getByRole("textbox", {
        name: "Research question",
      })
    ).toBeDisabled();

  });


  it("removes credentials for a deleted conversation", async () => {

    storeCredentials(credentials);

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        reply({
          detail: "Conversation unavailable.",
        }, 404)
      )
    );

    render(<ResearchCopilot persistent />);

    expect(
      await screen.findByText(
        "The saved conversation is no longer available."
      )
    ).toBeInTheDocument();

    expect(readCredentials()).toBeNull();

  });

});