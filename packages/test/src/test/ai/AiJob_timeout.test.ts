/**
 * @license
 * Copyright 2026 Steven Roussey <sroussey@gmail.com>
 * SPDX-License-Identifier: Apache-2.0
 */

import type { AiJobInput, AiProviderRunFn } from "@workglow/ai";
import { AiJob, getAiProviderRegistry } from "@workglow/ai";
import { AbortSignalJobError, PermanentJobError, RetryableJobError } from "@workglow/job-queue";
import { afterEach, describe, expect, it, vi } from "vitest";
import { advanceFakeTimers, flushAsyncWork } from "../helpers/advanceFakeTimers";

const PROVIDER = "TEST_AIJOB_TIMEOUT";

/** The error each SDK reports when its request is aborted (see the issue table). */
const ABORT_SHAPES: ReadonlyArray<{ readonly name: string; readonly make: () => unknown }> = [
  {
    name: "OpenAI/Anthropic APIUserAbortError",
    make: () => Object.assign(new Error("Request was aborted."), { name: "Error" }),
  },
  {
    name: "Gemini DOMException AbortError",
    make: () => new DOMException("The operation was aborted.", "AbortError"),
  },
  {
    name: "raw fetch abort reason",
    make: () => new Error("AI job timed out"),
  },
];

afterEach(() => {
  getAiProviderRegistry().unregisterProvider(PROVIDER);
  vi.useRealTimers();
});

function makeJobInput(overrides: Partial<AiJobInput> = {}): AiJobInput {
  return {
    taskType: "Test",
    requires: ["text.generation"],
    aiProvider: PROVIDER,
    taskInput: { model: { provider: PROVIDER, provider_config: {} } } as any,
    ...overrides,
  };
}

/** A run-fn that rejects with `makeError()` when the signal it was handed fires. */
function registerAbortRejectRunFn(makeError: () => unknown): void {
  const reg = getAiProviderRegistry();
  const runFn: AiProviderRunFn = async (_i, _m, signal) => {
    await new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(makeError()), { once: true });
    });
  };
  reg.registerRunFn(PROVIDER, { serves: ["text.generation"], runFn });
}

/** Attaches the rejection handler at once, so the rejection is never unhandled. */
function captureError(promise: Promise<void>): Promise<Error> {
  return promise.then(
    () => {
      throw new Error("expected the job to reject");
    },
    (err) => err as Error
  );
}

async function runUntilTimeout(timeoutMs: number): Promise<Error> {
  vi.useFakeTimers();
  const input = makeJobInput({ timeoutMs });
  const job = new AiJob({ queueName: PROVIDER, input });
  const ac = new AbortController();
  const settled = captureError(
    job.execute(input, { signal: ac.signal, updateProgress: async () => {} }, () => {})
  );
  await flushAsyncWork();
  await advanceFakeTimers(timeoutMs + 1);
  await flushAsyncWork();
  return settled;
}

describe("AiJob.execute timeout and abort classification", () => {
  for (const shape of ABORT_SHAPES) {
    it(`classifies the job timer as retryable for ${shape.name}`, async () => {
      registerAbortRejectRunFn(shape.make);

      const err = await runUntilTimeout(50);

      expect(err).toBeInstanceOf(RetryableJobError);
      expect(err).not.toBeInstanceOf(AbortSignalJobError);
      expect(err.message).toContain("Provider call timed out after 50 ms");
      expect(err.message).not.toContain("aborted for");
    });

    it(`classifies a parent abort as AbortSignalJobError for ${shape.name}`, async () => {
      registerAbortRejectRunFn(shape.make);
      const input = makeJobInput({ timeoutMs: 60_000 });
      const job = new AiJob({ queueName: PROVIDER, input });
      const ac = new AbortController();
      const settled = captureError(
        job.execute(input, { signal: ac.signal, updateProgress: async () => {} }, () => {})
      );

      ac.abort();

      const err = await settled;
      expect(err).toBeInstanceOf(AbortSignalJobError);
      expect(err).toBeInstanceOf(PermanentJobError);
      expect(err).not.toBeInstanceOf(RetryableJobError);
      expect(err.message).toContain("Provider call aborted");
    });
  }

  it("still classifies a provider error from the run-fn when neither signal fired", async () => {
    const reg = getAiProviderRegistry();
    const runFn: AiProviderRunFn = async () => {
      throw Object.assign(new Error("Too many requests"), { status: 429 });
    };
    reg.registerRunFn(PROVIDER, { serves: ["text.generation"], runFn });
    const input = makeJobInput();
    const job = new AiJob({ queueName: PROVIDER, input });
    const ac = new AbortController();

    const err = await captureError(
      job.execute(input, { signal: ac.signal, updateProgress: async () => {} }, () => {})
    );

    expect(err).toBeInstanceOf(RetryableJobError);
    expect(err.message).toContain("Rate limited by");
  });
});
