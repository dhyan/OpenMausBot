// Ollama driver — first-class local engine against a running `ollama serve`.
// OpenAI chat-completions shape at /v1, transcript-replay like grok.ts /
// openai-compat.ts. Keyless: no cloud credentials; Bearer "ollama" is only
// a placeholder some OpenAI clients send. Catalog comes from /v1/models and
// is enriched with /api/ps (loaded + context window) when available.
import type {
  DriverCreateInput,
  ModelCatalog,
  ProviderDriver,
  ProviderInstance,
  ProviderSnapshot,
  RuntimeEvent,
  RuntimeEventListener,
  SendTurnInput,
} from "../contracts.ts";
import { newEventId, newId } from "../contracts.ts";
import { appendNative } from "./native.ts";
import { contextWindowsFromPs } from "./local-inject.ts";

const DRIVER_KIND = "ollama";
const DEFAULT_URL = "http://127.0.0.1:11434/v1";
const PLACEHOLDER_KEY = "ollama";

const EMPTY_CATALOG: ModelCatalog = { default: "", options: [] };

export interface OllamaConfig {
  /** OpenAI-compatible base ending in /v1 — we append /chat/completions. */
  url: string;
}

/** Ensure a usable …/v1 base (accepts host-only or trailing slash). */
export function normalizeOllamaUrl(raw: string): string {
  let url = raw.trim().replace(/\/+$/, "");
  if (!url) return DEFAULT_URL;
  if (!/^https?:\/\//i.test(url)) url = `http://${url}`;
  if (!/\/v1$/i.test(url)) url = `${url}/v1`;
  return url;
}

/** Config url → OMB_OLLAMA_URL → OLLAMA_HOST → default loopback. */
export function resolveOllamaUrl(raw?: unknown): string {
  if (typeof raw === "string" && raw.trim()) return normalizeOllamaUrl(raw);
  const omb = process.env.OMB_OLLAMA_URL;
  if (omb?.trim()) return normalizeOllamaUrl(omb);
  const host = process.env.OLLAMA_HOST;
  if (host?.trim()) return normalizeOllamaUrl(host);
  return DEFAULT_URL;
}

function ollamaOrigin(url: string): string {
  return url.replace(/\/v1$/i, "");
}

function decodeConfig(raw: unknown): OllamaConfig {
  const o = (raw ?? {}) as Record<string, unknown>;
  return { url: resolveOllamaUrl(o.url) };
}

function loadedNamesFromPs(extra: unknown): Set<string> {
  const out = new Set<string>();
  const rec = extra && typeof extra === "object" ? (extra as { models?: unknown }) : null;
  if (!rec || !Array.isArray(rec.models)) return out;
  for (const m of rec.models) {
    if (!m || typeof m !== "object") continue;
    const row = m as { name?: unknown; model?: unknown };
    const id = typeof row.model === "string" ? row.model : typeof row.name === "string" ? row.name : null;
    if (!id) continue;
    out.add(id);
    out.add(id.split(":")[0]!);
  }
  return out;
}

export const OllamaDriver: ProviderDriver<OllamaConfig> = {
  driverKind: DRIVER_KIND,
  metadata: {
    displayName: "Ollama",
    supportsMultipleInstances: true,
    access: "custom",
  },
  models: EMPTY_CATALOG,
  install: {
    docsUrl: "https://ollama.com",
    signInCommand: "ollama serve",
    command: {
      darwin: "brew install ollama && ollama serve",
      linux: "curl -fsSL https://ollama.com/install.sh | sh && ollama serve",
      win32: "Install from https://ollama.com/download then run ollama serve",
    },
  },
  decodeConfig,
  defaultConfig: () => decodeConfig({}),

  async create(input: DriverCreateInput<OllamaConfig>): Promise<ProviderInstance> {
    const { instanceId, config } = input;
    const listeners = new Set<RuntimeEventListener>();
    const active = new Map<string, { abort: AbortController; turnId: string }>();
    let catalog: ModelCatalog = EMPTY_CATALOG;

    const emit = (event: RuntimeEvent) => {
      for (const l of [...listeners]) l(event);
    };
    const base = (threadId: string, turnId: string) => ({
      eventId: newEventId(),
      provider: DRIVER_KIND,
      threadId,
      turnId,
      createdAt: new Date().toISOString(),
    });

    const headers = (): Record<string, string> => ({
      authorization: `Bearer ${PLACEHOLDER_KEY}`,
      "content-type": "application/json",
    });

    const complete = async (
      messages: Array<{ role: string; content: string }>,
      model: string,
      opts: { stream: boolean; signal?: AbortSignal; onDelta?: (d: string) => void },
    ): Promise<{ text: string; usage: { input: number; output: number } | null }> => {
      const res = await fetch(`${config.url}/chat/completions`, {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ model, messages, stream: opts.stream }),
        signal: opts.signal ?? AbortSignal.timeout(120_000),
      });
      if (!res.ok) {
        const body = await res.text().catch(() => "");
        throw new Error(
          `ollama HTTP ${res.status}${body ? `: ${body.slice(0, 200)}` : ""}`,
        );
      }
      if (!opts.stream) {
        const json: any = await res.json();
        return {
          text: json.choices?.[0]?.message?.content ?? "",
          usage: json.usage
            ? {
                input: json.usage.prompt_tokens ?? 0,
                output: json.usage.completion_tokens ?? 0,
              }
            : null,
        };
      }
      let text = "";
      let usage: { input: number; output: number } | null = null;
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let chunk: any;
          try {
            chunk = JSON.parse(data);
          } catch {
            continue;
          }
          const delta = chunk.choices?.[0]?.delta?.content;
          if (delta) {
            text += delta;
            opts.onDelta?.(delta);
          }
          if (chunk.usage) {
            usage = {
              input: chunk.usage.prompt_tokens ?? 0,
              output: chunk.usage.completion_tokens ?? 0,
            };
          }
        }
      }
      return { text, usage };
    };

    const fetchModels = async (): Promise<void> => {
      try {
        const origin = ollamaOrigin(config.url);
        const [modelsRes, psRes] = await Promise.all([
          fetch(`${config.url}/models`, {
            headers: headers(),
            signal: AbortSignal.timeout(8_000),
          }),
          fetch(`${origin}/api/ps`, {
            headers: headers(),
            signal: AbortSignal.timeout(8_000),
          }).catch(() => null),
        ]);
        if (!modelsRes.ok) return;
        const json: any = await modelsRes.json();
        const rows: Array<{ id?: unknown; name?: unknown }> = Array.isArray(json)
          ? json
          : Array.isArray(json?.data)
            ? json.data
            : [];
        let windows = new Map<string, number>();
        let loaded = new Set<string>();
        if (psRes?.ok) {
          try {
            const ps = await psRes.json();
            windows = contextWindowsFromPs(ps);
            loaded = loadedNamesFromPs(ps);
          } catch {
            /* ps enrichment is optional */
          }
        }
        const seen = new Set<string>();
        const options: ModelCatalog["options"] = [];
        for (const row of rows) {
          const id = typeof row.id === "string" ? row.id : "";
          if (!id || seen.has(id)) continue;
          seen.add(id);
          const label =
            typeof row.name === "string" && row.name.trim() ? row.name : id;
          const ctx =
            windows.get(id) ?? windows.get(id.split(":")[0]!) ?? undefined;
          const isLoaded = loaded.has(id) || loaded.has(id.split(":")[0]!);
          options.push({
            id,
            label,
            ...(isLoaded ? { loaded: true } : {}),
            ...(ctx ? { contextWindow: ctx } : {}),
          });
        }
        // Pin loaded models first so the picker surfaces what's warm.
        options.sort((a, b) => Number(Boolean(b.loaded)) - Number(Boolean(a.loaded)));
        catalog = options.length
          ? { default: options[0]!.id, options }
          : EMPTY_CATALOG;
      } catch {
        // keep last catalog — never fail the instance on a catalog miss
      }
    };
    void fetchModels();

    const sendTurn = async (turn: SendTurnInput) => {
      const { threadId } = turn;
      const model = turn.model || catalog.default;
      if (!model) {
        throw new Error(
          "no Ollama models pulled — run `ollama pull <model>` then reopen the picker",
        );
      }
      if (active.has(threadId)) {
        throw new Error("a turn is already running on this thread");
      }
      const turnId = newId();
      const abort = new AbortController();
      active.set(threadId, { abort, turnId });

      const messages = [
        ...(turn.system ? [{ role: "system", content: turn.system }] : []),
        ...(turn.transcript ?? []).map((m) => ({
          role: m.role === "assistant" ? "assistant" : "user",
          content: m.text,
        })),
        { role: "user", content: turn.text },
      ];
      appendNative(threadId, {
        dir: "out",
        source: "ollama.chat.completions",
        msg: { model, messageCount: messages.length },
      });

      emit({ ...base(threadId, turnId), type: "turn.started" });
      emit({
        ...base(threadId, turnId),
        type: "session.started",
        sessionId: null,
        model,
      });

      (async () => {
        try {
          const { text, usage } = await complete(messages, model, {
            stream: true,
            signal: abort.signal,
            onDelta: (delta) =>
              emit({
                ...base(threadId, turnId),
                type: "content.delta",
                streamKind: "assistant_text",
                delta,
              }),
          });
          appendNative(threadId, {
            dir: "in",
            source: "ollama.chat.completions",
            msg: { textLength: text.length, usage },
          });
          if (text.trim()) {
            emit({
              ...base(threadId, turnId),
              type: "item.completed",
              itemType: "assistant_text",
              text,
            });
          }
          if (usage) {
            emit({
              ...base(threadId, turnId),
              type: "thread.token-usage.updated",
              ...usage,
            });
          }
          active.delete(threadId);
          emit({
            ...base(threadId, turnId),
            type: "turn.completed",
            ok: true,
            stopReason: null,
            cost: null,
            ...(usage ? { usage } : {}),
          });
        } catch (e) {
          active.delete(threadId);
          const aborted = (e as Error).name === "AbortError";
          if (!aborted) {
            emit({
              ...base(threadId, turnId),
              type: "runtime.error",
              message: (e as Error).message,
              setup: /ECONNREFUSED|fetch failed|network/i.test((e as Error).message),
            });
          }
          emit({
            ...base(threadId, turnId),
            type: "turn.completed",
            ok: false,
            stopReason: aborted ? "interrupted" : "error",
            cost: null,
          });
        }
      })();

      return { turnId };
    };

    const snapshot = async (): Promise<ProviderSnapshot> => {
      try {
        const res = await fetch(`${config.url}/models`, {
          headers: headers(),
          signal: AbortSignal.timeout(5_000),
        });
        if (!res.ok) {
          return {
            state: "unavailable",
            reason: `ollama returned HTTP ${res.status} — check \`ollama serve\``,
          };
        }
        return { state: "available", authenticated: true, version: null };
      } catch {
        return {
          state: "unavailable",
          reason: "ollama is not running — start it with `ollama serve`",
        };
      }
    };

    return {
      instanceId,
      driverKind: DRIVER_KIND,
      displayName: input.displayName,
      enabled: input.enabled,
      get models() {
        return catalog;
      },
      refreshModels: fetchModels,
      snapshot,
      adapter: {
        provider: DRIVER_KIND,
        capabilities: { sessionModelSwitch: "in-session" },
        sendTurn,
        interruptTurn: async (threadId) => active.get(threadId)?.abort.abort(),
        respondToRequest: async () => "unavailable" as const,
        hasSession: (threadId) => active.has(threadId),
        stopAll: async () => {
          for (const { abort } of active.values()) abort.abort();
        },
        onEvent: (listener) => {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
      },
      generateText: async (prompt: string) => {
        const model = catalog.default;
        if (!model) throw new Error("no Ollama models pulled");
        const { text } = await complete([{ role: "user", content: prompt }], model, {
          stream: false,
        });
        return text;
      },
      dispose: async () => {
        for (const { abort } of active.values()) abort.abort();
        listeners.clear();
      },
    };
  },
};
