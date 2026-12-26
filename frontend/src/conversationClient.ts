export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.PROD ? "" : "http://127.0.0.1:8000");

const STORAGE_KEY = "cardionexus.research-conversation.v1";

export interface ConversationCredentials {
  conversation_id: string;
  access_token: string;
}

export interface StoredMessage {
  position: number;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}

export interface ConversationHistory {
  conversation_id: string;
  messages: StoredMessage[];
  next_position: number;
}

export interface ToolEvidence {
  tool: string;
  arguments: Record<string, unknown>;
  result: unknown;
}

export interface PersistentAgentResponse {
  answer: string;
  model: string;
  tool_calls: ToolEvidence[];
  next_position: number;
}


export class ConversationApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ConversationApiError";
    this.status = status;
  }
}


function isCredentials(
  value: unknown
): value is ConversationCredentials {

  if (typeof value !== "object" || value === null) {
    return false;
  }

  const data = value as Record<string, unknown>;

  return (
    typeof data.conversation_id === "string" &&
    data.conversation_id.length > 0 &&
    typeof data.access_token === "string" &&
    data.access_token.length > 0
  );
}


export function readCredentials():
  ConversationCredentials | null {

  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);

    if (!raw) {
      return null;
    }

    const value: unknown = JSON.parse(raw);

    return isCredentials(value) ? value : null;

  } catch {
    return null;
  }
}


export function storeCredentials(
  credentials: ConversationCredentials
): void {

  window.localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(credentials)
  );
}


export function clearCredentials(): void {
  window.localStorage.removeItem(STORAGE_KEY);
}


function conversationPath(
  credentials: ConversationCredentials
): string {

  return (
    "/api/agent/conversations/" +
    encodeURIComponent(credentials.conversation_id)
  );
}


function accessHeaders(
  credentials: ConversationCredentials
): Record<string, string> {

  return {
    "X-Conversation-Token": credentials.access_token,
  };
}


async function request(
  path: string,
  options: RequestInit
): Promise<Response> {

  const response = await fetch(
    `${API_BASE_URL}${path}`,
    {
      ...options,
      cache: "no-store",
    }
  );

  if (!response.ok) {
    const error = await response.json()
      .catch(() => null);

    throw new ConversationApiError(
      typeof error?.detail === "string"
        ? error.detail
        : `Request failed (${response.status})`,
      response.status
    );
  }

  return response;
}


export async function createConversation():
  Promise<ConversationCredentials> {

  const response = await request(
    "/api/agent/conversations",
    { method: "POST" }
  );

  const data: unknown = await response.json();

  if (!isCredentials(data)) {
    throw new Error("Invalid conversation credentials.");
  }

  return data;
}


export async function loadConversation(
  credentials: ConversationCredentials
): Promise<ConversationHistory> {

  const response = await request(
    conversationPath(credentials),
    {
      method: "GET",
      headers: accessHeaders(credentials),
    }
  );

  const data: ConversationHistory = await response.json();

  if (
    data.conversation_id !== credentials.conversation_id ||
    !Array.isArray(data.messages) ||
    !Number.isSafeInteger(data.next_position) ||
    data.next_position < 0 ||
    data.messages.length % 2 !== 0
  ) {
    throw new Error("Invalid conversation history.");
  }

  const firstPosition =
    data.next_position - data.messages.length;

  if (
    firstPosition < 0 ||
    firstPosition % 2 !== 0 ||
    data.messages.some((message, index) =>
      message.position !== firstPosition + index ||
      message.role !== (
        index % 2 === 0 ? "user" : "assistant"
      ) ||
      typeof message.content !== "string"
    )
  ) {
    throw new Error("Invalid conversation message order.");
  }

  return data;
}


export async function sendPersistentQuestion(
  credentials: ConversationCredentials,
  question: string,
  expectedNextPosition: number
): Promise<PersistentAgentResponse> {

  const response = await request(
    `${conversationPath(credentials)}/chat`,
    {
      method: "POST",
      headers: {
        ...accessHeaders(credentials),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        expected_next_position: expectedNextPosition,
      }),
    }
  );

  const data: PersistentAgentResponse =
    await response.json();

  if (
    typeof data.answer !== "string" ||
    typeof data.model !== "string" ||
    !Array.isArray(data.tool_calls) ||
    data.next_position !== expectedNextPosition + 2
  ) {
    throw new Error("Invalid persistent chat response.");
  }

  return data;
}


export async function deleteConversation(
  credentials: ConversationCredentials
): Promise<void> {

  await request(
    conversationPath(credentials),
    {
      method: "DELETE",
      headers: accessHeaders(credentials),
    }
  );
}