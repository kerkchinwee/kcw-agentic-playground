const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface MessageResponse {
  text: string;
  source: string;
  tags: string[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${detail}`);
  }
  return response.json() as Promise<T>;
}

export function createSession(): Promise<{ session_id: string }> {
  return request("/sessions", { method: "POST", body: JSON.stringify({}) });
}

export function sendMessage(sessionId: string, message: string): Promise<MessageResponse> {
  return request(`/sessions/${sessionId}/messages`, {
    method: "POST",
    body: JSON.stringify({ message }),
  });
}

export function getHistory(sessionId: string): Promise<HistoryTurn[]> {
  return request(`/sessions/${sessionId}/history`);
}

export function deleteSession(sessionId: string): Promise<void> {
  return request(`/sessions/${sessionId}`, { method: "DELETE" });
}
