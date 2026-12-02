export const TITLE_GENERATION_HEADERS_TIMEOUT = 'title_generation_headers_timeout';
export const TITLE_GENERATION_BODY_TIMEOUT = 'title_generation_body_timeout';

type TitleGenerationTimeoutCode =
  | typeof TITLE_GENERATION_HEADERS_TIMEOUT
  | typeof TITLE_GENERATION_BODY_TIMEOUT;

export class TitleGenerationTimeoutError extends Error {
  code: TitleGenerationTimeoutCode;

  constructor(code: TitleGenerationTimeoutCode) {
    super('Title generation transport timed out');
    this.name = 'TitleGenerationTimeoutError';
    this.code = code;
  }
}

type TitleGenerationWatchdogOptions = {
  abortController: AbortController;
  headersTimeout: number;
  bodyTimeout: number;
};

type TitleGenerationWatchdog = {
  callback: {
    name: string;
    lc_prefer_streaming: boolean;
    handleLLMNewToken: () => void;
  };
  run: <T>(task: () => Promise<T>) => Promise<T>;
};

export function createTitleGenerationWatchdog({
  abortController,
  headersTimeout,
  bodyTimeout,
}: TitleGenerationWatchdogOptions): TitleGenerationWatchdog {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let rejectTimeout: ((error: TitleGenerationTimeoutError) => void) | undefined;
  let settled = false;

  const schedule = (timeout: number, code: TitleGenerationTimeoutCode) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      const error = new TitleGenerationTimeoutError(code);
      abortController.abort(error);
      rejectTimeout?.(error);
    }, timeout);
  };

  const timeout = new Promise<never>((_resolve, reject) => {
    rejectTimeout = reject;
  });

  const callback = {
    name: 'title-generation-watchdog',
    lc_prefer_streaming: true,
    handleLLMNewToken: () => {
      if (!settled) {
        schedule(bodyTimeout, TITLE_GENERATION_BODY_TIMEOUT);
      }
    },
  };

  const run = async <T>(task: () => Promise<T>): Promise<T> => {
    schedule(headersTimeout, TITLE_GENERATION_HEADERS_TIMEOUT);
    try {
      return await Promise.race([task(), timeout]);
    } finally {
      settled = true;
      clearTimeout(timer);
    }
  };

  return { callback, run };
}

/** The provider never started streaming before the first-response timeout fired. */
export function isTitleQueueTimeout(reason: unknown): boolean {
  return (
    reason instanceof TitleGenerationTimeoutError &&
    reason.code === TITLE_GENERATION_HEADERS_TIMEOUT
  );
}

type TitleAttempt<T> = (abortController: AbortController) => Promise<T | undefined>;

type QueuedTitleOptions<T> = {
  attempt: TitleAttempt<T>;
  /** Cancels the attempt in flight and any retry still waiting (Stop, failed turn). */
  signal?: AbortSignal;
  /** Resolves once the turn sharing the title's provider capacity has completed. */
  retryAfter?: Promise<void>;
  onRetry?: () => void;
};

async function runLinkedAttempt<T>(
  attempt: TitleAttempt<T>,
  signal?: AbortSignal,
): Promise<{ value: T | undefined; queueTimedOut: boolean }> {
  const abortController = new AbortController();
  const abort = () => abortController.abort();
  if (signal?.aborted) {
    abort();
  } else {
    signal?.addEventListener('abort', abort, { once: true });
  }
  try {
    const value = await attempt(abortController);
    return { value, queueTimedOut: isTitleQueueTimeout(abortController.signal.reason) };
  } finally {
    signal?.removeEventListener('abort', abort);
    if (!abortController.signal.aborted) {
      abortController.abort();
    }
  }
}

function waitForRetry(retryAfter: Promise<void>, signal?: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve(false);
      return;
    }
    const cancel = () => resolve(false);
    signal?.addEventListener('abort', cancel, { once: true });
    const settle = (ready: boolean) => {
      signal?.removeEventListener('abort', cancel);
      resolve(ready && signal?.aborted !== true);
    };
    retryAfter.then(
      () => settle(true),
      () => settle(false),
    );
  });
}

/**
 * Runs a title attempt linked to `signal`. An immediate title competes with its own
 * turn for provider capacity, so on a single-slot deployment it queues behind the
 * response and can reach the first-response timeout before the provider starts it.
 * Such an attempt consumed no output, so it is retried once after `retryAfter`
 * resolves; a cancelled turn aborts `signal` and retries nothing.
 */
export async function generateTitleWithQueueRetry<T>({
  attempt,
  signal,
  retryAfter,
  onRetry,
}: QueuedTitleOptions<T>): Promise<T | undefined> {
  const first = await runLinkedAttempt(attempt, signal);
  if (first.value != null || retryAfter == null || !first.queueTimedOut) {
    return first.value;
  }
  if (!(await waitForRetry(retryAfter, signal))) {
    return;
  }
  onRetry?.();
  const retry = await runLinkedAttempt(attempt, signal);
  return retry.value;
}
