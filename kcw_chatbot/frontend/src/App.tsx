import { useEffect, useRef, useState } from "react";
import * as api from "./api";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  source?: string;
  tags?: string[];
}

const SESSION_STORAGE_KEY = "kcw_chatbot_session_id";

const SOURCE_STYLES: Record<string, string> = {
  cache_rewrite: "bg-teal-100 text-teal-800",
  cache_fallback: "bg-amber-100 text-amber-800",
  full_reasoning: "bg-slate-100 text-slate-600",
  needs_human_feedback: "bg-red-100 text-red-800",
  needs_clarification: "bg-blue-100 text-blue-800",
};

function SourceBadge({ source, tags }: { source: string; tags?: string[] }) {
  const style = SOURCE_STYLES[source] ?? "bg-slate-100 text-slate-600";
  return (
    <div className="mt-1 flex flex-wrap gap-1">
      <span className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${style}`}>{source}</span>
      {tags?.map((tag) => (
        <span key={tag} className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-500">
          {tag}
        </span>
      ))}
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex items-center gap-1 rounded-2xl bg-slate-200 px-4 py-3">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="h-2 w-2 animate-bounce rounded-full bg-slate-500"
          style={{ animationDelay: `${i * 0.15}s` }}
        />
      ))}
    </div>
  );
}

export default function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isReady, setIsReady] = useState(false);

  const scrollAnchorRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    void resumeOrCreateSession();
  }, []);

  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  async function resumeOrCreateSession() {
    const existingId = localStorage.getItem(SESSION_STORAGE_KEY);
    if (existingId) {
      try {
        const history = await api.getHistory(existingId);
        setSessionId(existingId);
        setMessages(history.map((turn) => ({ role: turn.role, content: turn.content })));
        setIsReady(true);
        return;
      } catch {
        localStorage.removeItem(SESSION_STORAGE_KEY);
      }
    }
    await startNewSession();
  }

  async function startNewSession() {
    setError(null);
    try {
      const { session_id } = await api.createSession();
      localStorage.setItem(SESSION_STORAGE_KEY, session_id);
      setSessionId(session_id);
      setMessages([]);
    } catch (err) {
      setError(`Couldn't reach kcw_chatbot backend: ${(err as Error).message}`);
    } finally {
      setIsReady(true);
    }
  }

  async function handleNewChat() {
    if (sessionId) {
      await api.deleteSession(sessionId).catch(() => {});
      localStorage.removeItem(SESSION_STORAGE_KEY);
    }
    await startNewSession();
  }

  function autoGrow() {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  async function handleSend() {
    const text = input.trim();
    if (!text || !sessionId || isSending) return;

    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setInput("");
    requestAnimationFrame(autoGrow);
    setIsSending(true);
    setError(null);

    try {
      const reply = await api.sendMessage(sessionId, text);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: reply.text, source: reply.source, tags: reply.tags },
      ]);
    } catch (err) {
      setError(`Message failed: ${(err as Error).message}`);
    } finally {
      setIsSending(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  }

  return (
    <div className="flex h-dvh flex-col bg-slate-50">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 pt-[env(safe-area-inset-top)]">
        <div>
          <h1 className="text-base font-semibold text-slate-900">kcw_chatbot</h1>
          {sessionId && <p className="truncate text-xs text-slate-400">session {sessionId.slice(0, 8)}</p>}
        </div>
        <button
          onClick={() => void handleNewChat()}
          className="rounded-full bg-slate-900 px-3 py-1.5 text-sm font-medium text-white active:scale-95"
        >
          New chat
        </button>
      </header>

      <main className="flex-1 overflow-y-auto px-3 py-4">
        {!isReady ? (
          <p className="text-center text-sm text-slate-400">Connecting…</p>
        ) : messages.length === 0 ? (
          <p className="text-center text-sm text-slate-400">Say hello to get started.</p>
        ) : (
          <div className="flex flex-col gap-3">
            {messages.map((msg, i) => (
              <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                <div className="max-w-[85%]">
                  <div
                    className={`whitespace-pre-wrap rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed ${
                      msg.role === "user" ? "bg-slate-900 text-white" : "bg-slate-200 text-slate-900"
                    }`}
                  >
                    {msg.content}
                  </div>
                  {msg.role === "assistant" && msg.source && <SourceBadge source={msg.source} tags={msg.tags} />}
                </div>
              </div>
            ))}
            {isSending && (
              <div className="flex justify-start">
                <TypingIndicator />
              </div>
            )}
          </div>
        )}
        <div ref={scrollAnchorRef} />
      </main>

      {error && (
        <div className="mx-3 mb-2 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</div>
      )}

      <footer className="border-t border-slate-200 bg-white px-3 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
        <div className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              autoGrow();
            }}
            onKeyDown={handleKeyDown}
            placeholder="Message kcw_chatbot…"
            rows={1}
            disabled={!isReady || !sessionId}
            className="max-h-40 flex-1 resize-none rounded-2xl border border-slate-300 px-4 py-2.5 text-[15px] outline-none focus:border-slate-500 disabled:bg-slate-100"
          />
          <button
            onClick={() => void handleSend()}
            disabled={!input.trim() || isSending || !sessionId}
            className="rounded-full bg-slate-900 px-4 py-2.5 text-sm font-medium text-white active:scale-95 disabled:opacity-40"
          >
            Send
          </button>
        </div>
      </footer>
    </div>
  );
}
