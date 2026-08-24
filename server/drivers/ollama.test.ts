import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { recordEvents } from "../testing/events.ts";
import { normalizeOllamaUrl, OllamaDriver, resolveOllamaUrl } from "./ollama.ts";

describe("OllamaDriver", () => {
  const savedOmb = process.env.OMB_OLLAMA_URL;
  const savedHost = process.env.OLLAMA_HOST;

  beforeEach(() => {
    delete process.env.OMB_OLLAMA_URL;
    delete process.env.OLLAMA_HOST;
  });

  afterEach(() => {
    if (savedOmb === undefined) delete process.env.OMB_OLLAMA_URL;
    else process.env.OMB_OLLAMA_URL = savedOmb;
    if (savedHost === undefined) delete process.env.OLLAMA_HOST;
    else process.env.OLLAMA_HOST = savedHost;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("registers with the ollama kind and Ollama display name", () => {
    expect(OllamaDriver.driverKind).toBe("ollama");
    expect(OllamaDriver.metadata.displayName).toBe("Ollama");
    expect(OllamaDriver.metadata.access).toBe("custom");
  });

  it("defaults to the local Ollama OpenAI endpoint", () => {
    expect(OllamaDriver.defaultConfig().url).toBe("http://127.0.0.1:11434/v1");
  });

  it("normalizes urls without /v1 and strips trailing slashes", () => {
    expect(normalizeOllamaUrl("http://127.0.0.1:11434/")).toBe("http://127.0.0.1:11434/v1");
    expect(normalizeOllamaUrl("http://10.0.0.2:11434/v1/")).toBe("http://10.0.0.2:11434/v1");
    expect(normalizeOllamaUrl("127.0.0.1:11434")).toBe("http://127.0.0.1:11434/v1");
  });

  it("honours an explicit config url over env", () => {
    process.env.OMB_OLLAMA_URL = "http://env-should-lose:11434";
    const cfg = OllamaDriver.decodeConfig({ url: "http://192.168.1.5:11434/" });
    expect(cfg.url).toBe("http://192.168.1.5:11434/v1");
  });

  it("resolves OMB_OLLAMA_URL then OLLAMA_HOST", () => {
    process.env.OMB_OLLAMA_URL = "http://omb:11434";
    expect(resolveOllamaUrl()).toBe("http://omb:11434/v1");
    delete process.env.OMB_OLLAMA_URL;
    process.env.OLLAMA_HOST = "host.docker.internal:11434";
    expect(resolveOllamaUrl()).toBe("http://host.docker.internal:11434/v1");
  });

  it("reports unavailable when ollama is not reachable — without requiring a key", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("fetch failed");
      }),
    );
    const inst = await OllamaDriver.create({
      instanceId: "test-1",
      displayName: "Ollama",
      enabled: true,
      config: { url: "http://127.0.0.1:11434/v1" },
      environment: {},
    });
    const snap = await inst.snapshot();
    expect(snap.state).toBe("unavailable");
    expect(snap.reason).toMatch(/ollama is not running/i);
    await inst.dispose();
  });

  it("exposes a refreshed model catalog and enriches from /api/ps", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: string | URL | Request) => {
        const url = String(input);
        if (url.endsWith("/api/ps")) {
          return new Response(
            JSON.stringify({
              models: [{ name: "llama3.2:latest", model: "llama3.2:latest", context_length: 8192 }],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        if (url.endsWith("/models")) {
          return new Response(
            JSON.stringify({
              data: [{ id: "mistral:latest" }, { id: "llama3.2:latest", name: "Llama 3.2" }],
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        return new Response("not found", { status: 404 });
      }),
    );
    const inst = await OllamaDriver.create({
      instanceId: "test-models",
      displayName: "Ollama",
      enabled: true,
      config: { url: "http://127.0.0.1:11434/v1" },
      environment: {},
    });

    await inst.refreshModels?.();

    expect(inst.models.default).toBe("llama3.2:latest");
    expect(inst.models.options).toEqual([
      { id: "llama3.2:latest", label: "Llama 3.2", loaded: true, contextWindow: 8192 },
      { id: "mistral:latest", label: "mistral:latest" },
    ]);
    await inst.dispose();
  });

  it("streams a turn without an API key", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: string | URL | Request) => {
        const url = String(input);
        if (url.endsWith("/models")) {
          return new Response(
            JSON.stringify({ data: [{ id: "llama3.2:latest" }] }),
            { status: 200 },
          );
        }
        if (url.endsWith("/api/ps")) {
          return new Response(JSON.stringify({ models: [] }), { status: 200 });
        }
        return new Response(
          'data: {"choices":[{"delta":{"content":"hi"}}]}\n' +
            'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n' +
            "data: [DONE]\n",
          { status: 200, headers: { "content-type": "text/event-stream" } },
        );
      }),
    );
    const inst = await OllamaDriver.create({
      instanceId: "test-turn",
      displayName: "Ollama",
      enabled: true,
      config: { url: "http://127.0.0.1:11434/v1" },
      environment: {},
    });
    await inst.refreshModels?.();
    const recorder = recordEvents(inst.adapter);

    await inst.adapter.sendTurn({
      threadId: "thread",
      text: "hello",
      model: "llama3.2:latest",
    });
    const completed = await recorder.until((event) => event.type === "turn.completed");
    const deltas = recorder.events.filter((e) => e.type === "content.delta");

    expect(deltas).toHaveLength(1);
    expect(completed).toMatchObject({ ok: true, usage: { input: 4, output: 1 } });
    recorder.stop();
    await inst.dispose();
  });

  it("snapshot is available when /models succeeds", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ data: [] }), { status: 200 })),
    );
    const inst = await OllamaDriver.create({
      instanceId: "test-up",
      displayName: "Ollama",
      enabled: true,
      config: { url: "http://127.0.0.1:11434/v1" },
      environment: {},
    });
    const snap = await inst.snapshot();
    expect(snap).toEqual({ state: "available", authenticated: true, version: null });
    await inst.dispose();
  });
});
