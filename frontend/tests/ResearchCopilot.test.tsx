// @vitest-environment jsdom

import {
  describe,
  it,
  expect,
  vi,
  beforeEach,
  afterEach,
} from "vitest";

import {
  render,
  screen,
  cleanup,
  act,
} from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import "@testing-library/jest-dom/vitest";

import ResearchCopilot from "../src/ResearchCopilot";


const mockFetch = vi.fn();


function successfulResponse() {

  return {
    ok: true,
    status: 200,
    json: async () => ({
      answer: "The held-out macro F1 is **0.6155**.",
      model: "qwen3:4b-instruct",
      tool_calls: [
        {
          tool: "get_model_performance",
          arguments: {
            model: "cnn",
            stage: "S3",
          },
          result: {
            macro_f1: 0.6155,
          },
        },
      ],
    }),
  };

}


beforeEach(() => {

  mockFetch.mockReset();

  vi.stubGlobal("fetch", mockFetch);

});


afterEach(() => {

  cleanup();

  vi.unstubAllGlobals();

});


describe("ResearchCopilot", () => {


  it("renders the research copilot", () => {

    render(<ResearchCopilot />);

    expect(
      screen.getByRole("heading", {
        name: "AI Research Copilot",
      })
    ).toBeInTheDocument();

    expect(
      screen.getByRole("textbox", {
        name: "Research question",
      })
    ).toBeInTheDocument();

    expect(
      screen.getByRole("button", {
        name: "Send",
      })
    ).toBeDisabled();

  });


  it("submits a suggested question", async () => {

    mockFetch.mockResolvedValue(
      successfulResponse()
    );

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    await user.click(
      screen.getByRole("button", {
        name: "What is the macro F1 of CNN Stage 3?",
      })
    );

    expect(
      await screen.findByText("0.6155")
    ).toBeInTheDocument();

    expect(mockFetch).toHaveBeenCalledWith(

      expect.stringContaining(
        "/api/agent/chat"
      ),

      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          question:
            "What is the macro F1 of CNN Stage 3?",
        }),
      })

    );

  });


  it("submits a typed research question", async () => {

    mockFetch.mockResolvedValue(
      successfulResponse()
    );

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    await user.type(
      screen.getByRole("textbox", {
        name: "Research question",
      }),
      "What is CNN S3 macro F1?"
    );

    await user.click(
      screen.getByRole("button", {
        name: "Send",
      })
    );

    expect(
      await screen.findByText("0.6155")
    ).toBeInTheDocument();

    expect(
      screen.getByText(
        "What is CNN S3 macro F1?"
      )
    ).toBeInTheDocument();

  });


  it("displays retrieved MCP evidence", async () => {

    mockFetch.mockResolvedValue(
      successfulResponse()
    );

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    await user.click(
      screen.getByRole("button", {
        name: "What is the macro F1 of CNN Stage 3?",
      })
    );

    const evidence = await screen.findByText(
      /Retrieved evidence/
    );

    await user.click(evidence);

    expect(
      screen.getByText("get_model_performance")
    ).toBeInTheDocument();

    expect(
      evidence.closest("details")
    ).toHaveAttribute("open");

  });


  it("displays API errors", async () => {

    mockFetch.mockResolvedValue({
      ok: false,
      status: 502,
      json: async () => ({
        detail: "Research agent unavailable.",
      }),
    });

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    await user.click(
      screen.getByRole("button", {
        name: "What is the macro F1 of CNN Stage 3?",
      })
    );

    expect(
      await screen.findByText(
        "Research agent unavailable."
      )
    ).toBeInTheDocument();

  });


  it("disables input while processing", async () => {

    let complete!: (
      value: ReturnType<typeof successfulResponse>
    ) => void;

    const pendingResponse = new Promise<
      ReturnType<typeof successfulResponse>
    >(resolve => {

      complete = resolve;

    });

    mockFetch.mockReturnValue(pendingResponse);

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    await user.click(
      screen.getByRole("button", {
        name: "What is the macro F1 of CNN Stage 3?",
      })
    );

    expect(
      screen.getByRole("button", {
        name: "Processing...",
      })
    ).toBeDisabled();

    expect(
      screen.getByRole("textbox", {
        name: "Research question",
      })
    ).toBeDisabled();

    await act(async () => {

      complete(successfulResponse());

    });

    expect(
      await screen.findByText("0.6155")
    ).toBeInTheDocument();

  });


  it("clears the conversation", async () => {

    mockFetch.mockResolvedValue(
      successfulResponse()
    );

    const user = userEvent.setup();

    render(<ResearchCopilot />);

    await user.click(
      screen.getByRole("button", {
        name: "What is the macro F1 of CNN Stage 3?",
      })
    );

    await screen.findByText("0.6155");

    await user.click(
      screen.getByRole("button", {
        name: "Clear conversation",
      })
    );

    expect(
      screen.queryByText("0.6155")
    ).not.toBeInTheDocument();

    expect(
      screen.getByText(
        "What would you like to explore?"
      )
    ).toBeInTheDocument();

  });

});