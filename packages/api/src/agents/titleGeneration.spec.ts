import { FakeChatModel } from '@librechat/agents';
import { HumanMessage } from '@librechat/agents/langchain/messages';
import {
  generateTitleWithQueueRetry,
  TITLE_GENERATION_BODY_TIMEOUT,
  createTitleGenerationWatchdog,
  TITLE_GENERATION_HEADERS_TIMEOUT,
} from './titleGeneration';

const deferred = <T>() => {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
};

describe('createTitleGenerationWatchdog', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('allows a healthy title request to run longer than 45 seconds', async () => {
    const result = deferred<string>();
    const abortController = new AbortController();
    const watchdog = createTitleGenerationWatchdog({
      abortController,
      headersTimeout: 300_000,
      bodyTimeout: 900_000,
    });

    const pending = watchdog.run(() => result.promise);
    await jest.advanceTimersByTimeAsync(45_001);
    expect(abortController.signal.aborted).toBe(false);

    result.resolve('Ready');
    await expect(pending).resolves.toBe('Ready');
  });

  it('aborts when the provider sends no first chunk', async () => {
    const abortController = new AbortController();
    const watchdog = createTitleGenerationWatchdog({
      abortController,
      headersTimeout: 100,
      bodyTimeout: 200,
    });

    const pending = watchdog.run(() => new Promise<string>(() => undefined));
    const rejection = pending.catch((error) => error);
    await jest.advanceTimersByTimeAsync(100);

    await expect(rejection).resolves.toMatchObject({ code: TITLE_GENERATION_HEADERS_TIMEOUT });
    expect(abortController.signal.aborted).toBe(true);
    expect(abortController.signal.reason).toMatchObject({
      code: TITLE_GENERATION_HEADERS_TIMEOUT,
    });
  });

  it('resets the body timer for every streamed chunk', async () => {
    const result = deferred<string>();
    const abortController = new AbortController();
    const watchdog = createTitleGenerationWatchdog({
      abortController,
      headersTimeout: 100,
      bodyTimeout: 50,
    });

    const pending = watchdog.run(() => result.promise);
    await jest.advanceTimersByTimeAsync(90);
    watchdog.callback.handleLLMNewToken();
    await jest.advanceTimersByTimeAsync(49);
    watchdog.callback.handleLLMNewToken();
    await jest.advanceTimersByTimeAsync(49);
    expect(abortController.signal.aborted).toBe(false);

    result.resolve('Ready');
    await expect(pending).resolves.toBe('Ready');
  });

  it('aborts when an active stream stops producing chunks', async () => {
    const abortController = new AbortController();
    const watchdog = createTitleGenerationWatchdog({
      abortController,
      headersTimeout: 100,
      bodyTimeout: 50,
    });

    const pending = watchdog.run(() => new Promise<string>(() => undefined));
    watchdog.callback.handleLLMNewToken();
    const rejection = pending.catch((error) => error);
    await jest.advanceTimersByTimeAsync(50);

    await expect(rejection).resolves.toMatchObject({ code: TITLE_GENERATION_BODY_TIMEOUT });
    expect(abortController.signal.aborted).toBe(true);
  });

  it('makes LangChain invoke the model streaming path', async () => {
    const watchdog = createTitleGenerationWatchdog({
      abortController: new AbortController(),
      headersTimeout: 100,
      bodyTimeout: 100,
    });
    const onToken = jest.spyOn(watchdog.callback, 'handleLLMNewToken');
    const model = new FakeChatModel({ responses: ['Ready'] });

    const result = await watchdog.run(() =>
      model.invoke([new HumanMessage('Generate a title')], {
        callbacks: [watchdog.callback],
      }),
    );

    expect(result.content).toBe('Ready');
    expect(onToken).toHaveBeenCalled();
  });
});

describe('generateTitleWithQueueRetry', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  /** Mirrors `AgentClient.titleConvo`: the watchdog owns the deadline and a
   *  failed attempt resolves to `undefined` instead of throwing. */
  const titleAttempt = (provider: (signal: AbortSignal) => Promise<string>) =>
    jest.fn(async (abortController: AbortController) => {
      const watchdog = createTitleGenerationWatchdog({
        abortController,
        headersTimeout: 100,
        bodyTimeout: 50,
      });
      try {
        return await watchdog.run(() => provider(abortController.signal));
      } catch {
        return undefined;
      }
    });

  /** A single-slot provider: nothing arrives until the slot holder releases it. */
  const queuedProvider = () => {
    const free = deferred<void>();
    const provider = jest.fn(async (signal: AbortSignal) => {
      await new Promise<void>((resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason), { once: true });
        free.promise.then(resolve);
      });
      return 'Queued title';
    });
    return { provider, release: () => free.resolve() };
  };

  it('retries a title that timed out queued behind its turn once the turn completes', async () => {
    const { provider, release } = queuedProvider();
    const attempt = titleAttempt(provider);
    const turn = deferred<void>();
    const onRetry = jest.fn();

    const pending = generateTitleWithQueueRetry({ attempt, retryAfter: turn.promise, onRetry });
    await jest.advanceTimersByTimeAsync(100);
    expect(attempt).toHaveBeenCalledTimes(1);
    expect(attempt.mock.calls[0][0].signal.aborted).toBe(true);

    await jest.advanceTimersByTimeAsync(1_000);
    expect(attempt).toHaveBeenCalledTimes(1);

    release();
    turn.resolve();
    await expect(pending).resolves.toBe('Queued title');
    expect(attempt).toHaveBeenCalledTimes(2);
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('retries at most once', async () => {
    const attempt = titleAttempt(() => new Promise<string>(() => undefined));

    const pending = generateTitleWithQueueRetry({ attempt, retryAfter: Promise.resolve() });
    await jest.advanceTimersByTimeAsync(200);

    await expect(pending).resolves.toBeUndefined();
    expect(attempt).toHaveBeenCalledTimes(2);
  });

  it('does not replay a title whose stream stalled after partial output', async () => {
    const attempt = jest.fn(async (abortController: AbortController) => {
      const watchdog = createTitleGenerationWatchdog({
        abortController,
        headersTimeout: 100,
        bodyTimeout: 50,
      });
      try {
        return await watchdog.run(() => {
          watchdog.callback.handleLLMNewToken();
          return new Promise<string>(() => undefined);
        });
      } catch {
        return undefined;
      }
    });

    const pending = generateTitleWithQueueRetry({ attempt, retryAfter: Promise.resolve() });
    await jest.advanceTimersByTimeAsync(50);

    await expect(pending).resolves.toBeUndefined();
    expect(attempt).toHaveBeenCalledTimes(1);
  });

  it('does not retry without a completed turn to wait for', async () => {
    const attempt = titleAttempt(() => new Promise<string>(() => undefined));

    const pending = generateTitleWithQueueRetry({ attempt });
    await jest.advanceTimersByTimeAsync(100);

    await expect(pending).resolves.toBeUndefined();
    expect(attempt).toHaveBeenCalledTimes(1);
  });

  it('cancels a waiting retry when the turn is stopped', async () => {
    const attempt = titleAttempt(() => new Promise<string>(() => undefined));
    const stop = new AbortController();

    const pending = generateTitleWithQueueRetry({
      attempt,
      signal: stop.signal,
      retryAfter: new Promise<void>(() => undefined),
    });
    await jest.advanceTimersByTimeAsync(100);
    stop.abort();

    await expect(pending).resolves.toBeUndefined();
    expect(attempt).toHaveBeenCalledTimes(1);
  });

  it('aborts the attempt in flight when the turn is stopped', async () => {
    const { provider } = queuedProvider();
    const attempt = titleAttempt(provider);
    const stop = new AbortController();

    const pending = generateTitleWithQueueRetry({
      attempt,
      signal: stop.signal,
      retryAfter: Promise.resolve(),
    });
    await jest.advanceTimersByTimeAsync(10);
    stop.abort();

    await expect(pending).resolves.toBeUndefined();
    expect(attempt).toHaveBeenCalledTimes(1);
    expect(attempt.mock.calls[0][0].signal.aborted).toBe(true);
  });
});
