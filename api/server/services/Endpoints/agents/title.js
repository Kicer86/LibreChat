const {
  isEnabled,
  publishConversationTitle,
  generateTitleWithQueueRetry,
  createTitleGenerationTracker,
} = require('@librechat/api');
const { logger } = require('@librechat/data-schemas');
const { CacheKeys } = require('librechat-data-provider');
const getLogStores = require('~/cache/getLogStores');
const { saveConvo, getConvo } = require('~/models');
const { resolveConversationTitle } = require('../titlePolicy');

/**
 * Add title to conversation in a way that avoids memory retention.
 *
 * @param {ServerRequest} req
 * @param {Object} params
 * @param {string} params.text - The user's first message.
 * @param {TMessage} [params.response] - The assistant response (legacy/`final` timing only).
 * @param {AgentClient} params.client
 * @param {string} [params.conversationId] - Required for `immediate` timing, where
 *   `response` is not yet available; falls back to `response.conversationId`.
 * @param {boolean} [params.immediate] - When true, the title is generated in parallel
 *   with the response (from the user's first message) and persisted to the conversation
 *   only after `convoReady` resolves (the conversation row must exist for `noUpsert`).
 * @param {Promise<void>} [params.convoReady] - Resolves once the conversation has been
 *   persisted; awaited before saving the title in `immediate` mode.
 * @param {AbortSignal} [params.signal] - When aborted (e.g. the user stops an
 *   immediate-mode generation), cancels the in-flight title model call so a
 *   turn stopped before the title finished does not consume the title model. A
 *   title that already finished generating is still persisted and surfaced.
 * @param {AbortSignal} [params.discardSignal] - When aborted, discards an
 *   already-generated title instead of persisting it. Used only when this stream
 *   is superseded by a newer run (or the turn failed), so a stale title does not
 *   clobber the conversation now owned by the newer run. A plain user Stop does
 *   NOT abort this — its generated title is kept.
 * @param {Promise<void>} [params.retryAfter] - Resolves once the turn completed. An
 *   immediate title that timed out waiting for the provider's first response (queued
 *   behind its own turn) is retried once after it; `signal` cancels that retry.
 * @param {(params: { conversationId: string, title: string }) => Promise<void>|void} [params.onTitleGenerated]
 *   Called after caching the title for the live stream.
 */
const addTitle = async (
  req,
  {
    text,
    response,
    client,
    conversationId,
    immediate = false,
    convoReady,
    signal,
    discardSignal,
    retryAfter,
    onTitleGenerated,
  },
) => {
  const convoId = conversationId ?? response?.conversationId;
  if (!convoId) {
    logger.warn('[addTitle] Missing conversationId; skipping title generation');
    return;
  }

  const userId = req?.user?.id;
  const tracker =
    userId == null
      ? null
      : createTitleGenerationTracker({
          cache: getLogStores(CacheKeys.TITLE_GENERATION),
          logger,
          userId,
          conversationId: convoId,
        });
  const { TITLE_CONVO = true } = process.env ?? {};
  if (!isEnabled(TITLE_CONVO)) {
    await tracker?.unavailable();
    return;
  }

  if (client.options.titleConvo === false) {
    await tracker?.unavailable();
    return;
  }

  // Skip title generation for temporary conversations
  if (req?.body?.isTemporary) {
    await tracker?.unavailable();
    return;
  }

  const titleCache = getLogStores(CacheKeys.GEN_TITLE);
  const key = `${req.user.id}-${convoId}`;
  try {
    await tracker?.pending();
    if (!client || typeof client.titleConvo !== 'function') {
      await tracker?.unavailable();
      return;
    }
    /** `signal` (Stop) aborts each attempt so a cancelled turn does not consume the
     *  title model or surface a title. */
    const generatedTitle = await generateTitleWithQueueRetry({
      signal,
      retryAfter,
      attempt: (abortController) => client.titleConvo({ text, abortController, immediate }),
      onRetry: () => logger.debug(`[${key}] Retrying title queued behind its response`),
    });

    if (!generatedTitle) {
      logger.debug(`[${key}] No title generated`);
      if (signal?.aborted) {
        await tracker?.cancelled();
      } else {
        await tracker?.error('title_generation_failed');
      }
      return;
    }

    const title = resolveConversationTitle(req, generatedTitle);
    if (title == null) {
      await tracker?.unavailable();
      return;
    }

    const publishedTitle = await publishConversationTitle(
      { saveConvo, getConvo, titleCache },
      {
        ctx: {
          userId: req?.user?.id,
          isTemporary: req?.resolvedConversation?.isTemporary ?? req?.body?.isTemporary,
          expiredAt: req?.resolvedConversation?.expiredAt,
          interfaceConfig: req?.config?.interfaceConfig,
        },
        conversationId: convoId,
        title,
        convoReady,
        discardSignal,
        signal,
        onTitleGenerated,
      },
    );
    if (discardSignal?.aborted) {
      await tracker?.discarded();
    } else if (publishedTitle != null) {
      await tracker?.complete(publishedTitle);
    } else {
      await tracker?.error('title_publication_failed');
    }
  } catch (error) {
    logger.error('Error generating title:', error);
    await tracker?.error('title_generation_failed').catch(() => {});
  }
};

module.exports = addTitle;
