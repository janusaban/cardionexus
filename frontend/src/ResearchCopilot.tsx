import { useState } from "react";
import type { FormEvent } from "react";

import ReactMarkdown from "react-markdown";

import "./ResearchCopilot.css";


const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  "http://127.0.0.1:8000";


interface ToolEvidence {
  tool: string;
  arguments: Record<string, unknown>;
  result: unknown;
}


interface AgentResponse {
  answer: string;
  model: string;
  tool_calls: ToolEvidence[];
}


interface ChatTurn {
  question: string;
  response?: AgentResponse;
  error?: string;
}


const SUGGESTED_QUESTIONS = [
  "How many heartbeats are in our held-out dataset?",
  "Compare CNN Stage 3 and XGBoost Stage 3.",
  "What is the macro F1 of CNN Stage 3?",
  "Explain heartbeat row 0 using CNN Stage 3.",
];


export default function ResearchCopilot() {

  const [question, setQuestion] = useState("");

  const [turns, setTurns] = useState<ChatTurn[]>([]);

  const [loading, setLoading] = useState(false);


  async function askQuestion(text: string) {

    const trimmed = text.trim();

    if (!trimmed || loading) {
      return;
    }

    setQuestion("");
    setLoading(true);

    setTurns(previous => [
      ...previous,
      { question: trimmed },
    ]);

    try {

      const response = await fetch(
        `${API_BASE_URL}/api/agent/chat`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: trimmed,
          }),
        }
      );

      if (!response.ok) {

        const error = await response.json()
          .catch(() => null);

        throw new Error(
          typeof error?.detail === "string"
            ? error.detail
            : `Request failed (${response.status})`
        );
      }

      const data: AgentResponse =
        await response.json();

      if (
        typeof data.answer !== "string" ||
        !Array.isArray(data.tool_calls)
      ) {
        throw new Error("Invalid agent response.");
      }

      setTurns(previous =>

        previous.map((turn, index) =>

          index === previous.length - 1
            ? { ...turn, response: data }
            : turn

        )
      );

    } catch (error) {

      const message =
        error instanceof Error
          ? error.message
          : "Unable to contact the research agent.";

      setTurns(previous =>

        previous.map((turn, index) =>

          index === previous.length - 1
            ? { ...turn, error: message }
            : turn

        )
      );

    } finally {

      setLoading(false);

    }
  }


  function handleSubmit(
    event: FormEvent<HTMLFormElement>
  ) {

    event.preventDefault();

    void askQuestion(question);

  }


  return (

    <section className="copilot-panel">

      <header className="copilot-header">

        <div>

          <h2>AI Research Copilot</h2>

          <p>
            Explore CardioNexus research data
            using natural language.
          </p>

        </div>

        <span className="copilot-model">
          Qwen3 4B · Local LLM
        </span>

      </header>


      {turns.length === 0 && (

        <div className="copilot-welcome">

          <h3>What would you like to explore?</h3>

          <div className="copilot-suggestions">

            {SUGGESTED_QUESTIONS.map(text => (

              <button
                key={text}
                disabled={loading}
                onClick={() => void askQuestion(text)}
              >
                {text}
              </button>

            ))}

          </div>

        </div>

      )}


      <div
        className="copilot-conversation"
        aria-live="polite"
      >

        {turns.map((turn, index) => (

          <div
            key={index}
            className="copilot-turn"
          >

            <div className="copilot-user">

              <span>You</span>

              <p>{turn.question}</p>

            </div>


            {turn.response && (

              <div className="copilot-assistant">

                <strong>CardioNexus</strong>

                <ReactMarkdown>
                  {turn.response.answer}
                </ReactMarkdown>


                <details className="copilot-evidence">

                  <summary>

                    Retrieved evidence (
                    {turn.response.tool_calls.length}
                    {" "}tool calls)

                  </summary>


                  {turn.response.tool_calls.map(
                    (call, callIndex) => (

                      <div
                        key={callIndex}
                        className="copilot-tool"
                      >

                        <strong>{call.tool}</strong>

                        <p>Arguments</p>

                        <pre>
                          {JSON.stringify(
                            call.arguments,
                            null,
                            2
                          )}
                        </pre>

                        <p>Research evidence</p>

                        <pre>
                          {JSON.stringify(
                            call.result,
                            null,
                            2
                          )}
                        </pre>

                      </div>

                    )
                  )}

                </details>

              </div>

            )}


            {turn.error && (

              <p className="copilot-error">

                {turn.error}

              </p>

            )}

          </div>

        ))}


        {loading && (

          <div className="copilot-loading">
            Retrieving research data and generating
            an answer...
          </div>

        )}

      </div>


      <form
        className="copilot-form"
        onSubmit={handleSubmit}
      >

        <textarea
          value={question}
          onChange={event =>
            setQuestion(event.target.value)
          }
          placeholder="Ask a research question..."
          maxLength={1000}
          rows={3}
          disabled={loading}
          aria-label="Research question"
        />

        <div className="copilot-actions">

          <button
            type="button"
            className="copilot-clear"
            onClick={() => setTurns([])}
            disabled={loading || turns.length === 0}
          >
            Clear conversation
          </button>

          <button
            type="submit"
            className="copilot-send"
            disabled={loading || !question.trim()}
          >
            {loading ? "Processing..." : "Send"}
          </button>

        </div>

      </form>

      <p className="copilot-disclaimer">

        Research use only. AI responses may contain
        errors. Verify results against retrieved
        evidence.

      </p>

    </section>

  );
}