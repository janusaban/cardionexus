import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

import "katex/dist/katex.min.css";

import "./ResearchCopilot.css";


import {
  API_BASE_URL,
  ConversationApiError,
  createConversation,
  loadConversation,
  sendPersistentQuestion,
  deleteConversation,
  readCredentials,
  storeCredentials,
  clearCredentials,
} from "./conversationClient";

import type {
  ConversationCredentials,
  ConversationHistory,
} from "./conversationClient";

const PERSISTENCE_ENABLED =
  import.meta.env.VITE_CONVERSATION_PERSISTENCE !== undefined
    ? import.meta.env.VITE_CONVERSATION_PERSISTENCE === "true"
    : import.meta.env.PROD;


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
  restored?: boolean;
}


interface HistoryMessage {
  role: "user" | "assistant";
  content: string;
}

const MAX_HISTORY_TURNS = 3;
const MAX_HISTORY_MESSAGE_CHARS = 2000;


function buildHistory(turns: ChatTurn[]): HistoryMessage[] {
  return turns
    .filter(turn => turn.response && !turn.error)
    .slice(-MAX_HISTORY_TURNS)
    .flatMap(turn => {
      const answer = turn.response?.answer.trim();

      if (!answer) {
        return [];
      }

      return [
        {
          role: "user" as const,
          content: turn.question.slice(0, MAX_HISTORY_MESSAGE_CHARS),
        },
        {
          role: "assistant" as const,
          content: answer.slice(0, MAX_HISTORY_MESSAGE_CHARS),
        },
      ];
    });
}


const SUGGESTED_QUESTIONS = [
  "How many heartbeats are in our held-out dataset?",
  "Compare CNN Stage 3 and XGBoost Stage 3.",
  "What is the macro F1 of CNN Stage 3?",
  "Explain heartbeat row 0 using CNN Stage 3.",
];


function restoreTurns(
  history: ConversationHistory
): ChatTurn[] {

  const restored: ChatTurn[] = [];

  for (let index = 0; index < history.messages.length; index += 2) {

    restored.push({
      question: history.messages[index].content,
      response: {
        answer: history.messages[index + 1].content,
        model: "",
        tool_calls: [],
      },
      restored: true,
    });

  }

  return restored;
}


function forgetCredentials(
  credentials: ConversationCredentials
): void {

  if (
    readCredentials()?.conversation_id ===
    credentials.conversation_id
  ) {
    clearCredentials();
  }

}


export default function ResearchCopilot({
  persistent = PERSISTENCE_ENABLED,
}: {
  persistent?: boolean;
} = {}) {

  const [question, setQuestion] = useState("");

  const [turns, setTurns] = useState<ChatTurn[]>([]);

  const [initialCredentials] = useState(
    () => persistent ? readCredentials() : null
  );

  const [credentials, setCredentials] =
    useState<ConversationCredentials | null>(
      initialCredentials
    );

  const [nextPosition, setNextPosition] = useState(0);

  const [restoring, setRestoring] =
    useState(Boolean(initialCredentials));

  const [operation, setOperation] = useState<
    "idle" | "sending" | "clearing"
  >("idle");

  const [notice, setNotice] = useState("");

  const [needsRestore, setNeedsRestore] =
    useState(false);

  const loading = restoring || operation !== "idle";
  const chatDisabled = loading || needsRestore;


  useEffect(() => {

    if (!initialCredentials) {
      return;
    }

    let active = true;

    void loadConversation(initialCredentials)
      .then(history => {

        if (!active) {
          return;
        }

        setTurns(restoreTurns(history));
        setNextPosition(history.next_position);
        setNeedsRestore(false);

      })
      .catch(error => {

        if (!active) {
          return;
        }

        if (
          error instanceof ConversationApiError &&
          error.status === 404
        ) {

          try {
            forgetCredentials(initialCredentials);
            setCredentials(null);
            setNextPosition(0);
            setNotice("The saved conversation is no longer available.");
          } catch {
            setNeedsRestore(true);
            setNotice("Unable to remove expired conversation credentials.");
          }

        } else {

          setNeedsRestore(true);
          setNotice(
            "Unable to restore the conversation. Refresh to retry."
          );

        }

      })
      .finally(() => {
        if (active) {
          setRestoring(false);
        }
      });

    return () => {
      active = false;
    };

  }, [initialCredentials]);


  async function askQuestion(text: string) {

    const trimmed = text.trim();

    if (!trimmed || chatDisabled) {
      return;
    }

    const history = buildHistory(turns);

    setQuestion("");
    setNotice("");
    setOperation("sending");

    setTurns(previous => [
      ...previous,
      { question: trimmed },
    ]);

    try {

      let data: AgentResponse;

      if (persistent) {

        let activeCredentials = credentials;
        let position = nextPosition;

        if (!activeCredentials) {

          activeCredentials = await createConversation();

          try {
            storeCredentials(activeCredentials);
          } catch {

            await deleteConversation(activeCredentials)
              .catch(() => undefined);

            throw new Error(
              "Unable to save conversation credentials in this browser."
            );

          }

          setCredentials(activeCredentials);

          position = 0;

        }

        const result = await sendPersistentQuestion(
          activeCredentials,
          trimmed,
          position
        );

        data = result;

        setNextPosition(result.next_position);

      } else {

        const response = await fetch(
          `${API_BASE_URL}/api/agent/chat`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              question: trimmed,
              ...(history.length > 0 ? { history } : {}),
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

        data = await response.json();

        if (
          typeof data.answer !== "string" ||
          !Array.isArray(data.tool_calls)
        ) {
          throw new Error("Invalid agent response.");
        }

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

      if (
        persistent &&
        error instanceof ConversationApiError &&
        [401, 404, 409].includes(error.status)
      ) {

        setNeedsRestore(true);
        setNotice(
          "Refresh the page to reload the saved conversation."
        );

      }

    } finally {

      setOperation("idle");

    }
  }


  async function clearConversation() {

    if (loading) {
      return;
    }

    if (persistent && credentials) {

      if (!window.confirm(
        "Permanently delete this conversation and its saved messages?"
      )) {
        return;
      }

      setOperation("clearing");

      try {

        try {
          await deleteConversation(credentials);
        } catch (error) {
          if (
            !(error instanceof ConversationApiError) ||
            error.status !== 404
          ) {
            throw error;
          }
        }

        forgetCredentials(credentials);

        setCredentials(null);
        setNextPosition(0);

      } catch {

        setNotice(
          "Unable to clear the saved conversation. Please retry."
        );

        return;

      } finally {

        setOperation("idle");

      }

    }

    setTurns([]);
    setQuestion("");
    setNeedsRestore(false);
    setNotice("");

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


      {turns.length === 0 && !restoring && (

        <div className="copilot-welcome">

          <h3>What would you like to explore?</h3>

          <div className="copilot-suggestions">

            {SUGGESTED_QUESTIONS.map(text => (

              <button
                key={text}
                disabled={chatDisabled}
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

                <div className="copilot-markdown">
  <ReactMarkdown
    remarkPlugins={[remarkGfm, remarkMath]}
    rehypePlugins={[rehypeKatex]}
    components={{
      table: ({ children }) => (
        <div className="copilot-table-scroll">
          <table>{children}</table>
        </div>
      ),
    }}
  >
    {turn.response.answer}
  </ReactMarkdown>
</div>


                {turn.restored ? (
                  <p className="copilot-disclaimer">
                    Saved answer. Retrieved tool evidence is not
                    retained for restored messages.
                  </p>
                ) : (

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
                )}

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
            {restoring
              ? "Restoring saved conversation..."
              : operation === "clearing"
                ? "Deleting saved conversation..."
                : "Retrieving research data and generating an answer..."}
          </div>

        )}

      </div>


      {notice && (
        <p className="copilot-error" role="alert">
          {notice}
        </p>
      )}

      <form
        className="copilot-form"
        onSubmit={handleSubmit}
      >

        <textarea
  value={question}
  onChange={event =>
    setQuestion(event.target.value)
  }
  onKeyDown={event => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();

      if (!chatDisabled && question.trim()) {
        event.currentTarget.form?.requestSubmit();
      }
    }
  }}
  placeholder="Ask a research question..."
  maxLength={1000}
  rows={3}
  disabled={chatDisabled}
  aria-label="Research question"
/>

        <div className="copilot-actions">

          <button
            type="button"
            className="copilot-clear"
            onClick={() => void clearConversation()}
            disabled={loading || (turns.length === 0 && !credentials)}
          >
            Clear conversation
          </button>

          <button
            type="submit"
            className="copilot-send"
            disabled={chatDisabled || !question.trim()}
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
