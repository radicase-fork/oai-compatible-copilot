import * as vscode from "vscode";
import {
	ProvideLanguageModelChatResponseOptions,
	LanguageModelChatRequestMessage,
	LanguageModelToolCallPart,
	LanguageModelResponsePart2,
	LanguageModelThinkingPart,
	Progress,
	CancellationToken,
} from "vscode";
import { HFModelItem, CustomDataPartMimeTypes, TokenUsage } from "./types";
import { tryParseJSONObject } from "./utils";
import { logger } from "./logger";
import { VersionManager } from "./versionManager";

/**
 * Marker included in the error message thrown when a full-response XML tool call
 * is detected in the text stream and the request should be re-sent.
 */
export const XML_TOOL_CALL_DETECTED = "XML_TOOL_CALL_DETECTED";

/**
 * Type guard: whether the given error signals an XML tool-call re-request.
 * @param err Unknown error value.
 */
export function isXmlToolCallDetectedError(err: unknown): boolean {
	return err instanceof Error && err.message.includes(XML_TOOL_CALL_DETECTED);
}

export abstract class CommonApi<TMessage, TRequestBody> {
	/** Buffer for assembling streamed tool calls by index. */
	protected _toolCallBuffers: Map<number, { id?: string; name?: string; args: string }> = new Map<
		number,
		{ id?: string; name?: string; args: string }
	>();

	/** Indices for which a tool call has been fully emitted. */
	protected _completedToolCallIndices = new Set<number>();

	/** Track if we emitted any assistant text before seeing tool calls (SSE-like begin-tool-calls hint). */
	protected _hasEmittedAssistantText = false;

	/** Track if we emitted any text. */
	protected _hasEmittedText = false;

	/** Track if we emitted any thinking text. */
	protected _hasEmittedThinking = false;

	/** Track if we emitted the begin-tool-calls whitespace flush. */
	protected _emittedBeginToolCallsHint = false;

	// XML think block parsing state
	protected _xmlThinkActive = false;
	protected _xmlThinkDetectionAttempted = false;

	// XML tool-call detection gate state (per-model `xmlToolCallTags` config)
	/** Configured XML tag names to detect (empty = gate disabled). */
	protected _xmlToolCallTags: string[] = [];
	/** Whether buffered text was confirmed as an XML tool-call response (buffering mode). */
	protected _xmlToolCallBuffering = false;
	/** Whether the gate has been resolved (pass-through or detected), disabling further gating. */
	protected _xmlToolCallGateResolved = false;
	/** The configured tag whose opening tag was detected at the response start. */
	protected _xmlToolCallMatchedTag: string | null = null;
	/** Accumulated assistant text while the gate is undecided or buffering. */
	protected _xmlToolCallTextBuffer = "";
	/** Whether any tool call parts were emitted during this response. */
	protected _toolCallPartsEmitted = false;

	// Thinking content state management
	protected _currentThinkingId: string | null = null;

	/** Buffer for accumulating thinking content before emitting. */
	protected _thinkingBuffer = "";

	/** Timer for delayed flushing of thinking buffer. */
	protected _thinkingFlushTimer: NodeJS.Timeout | null = null;

	/** System prompts to include in requests. */
	protected _systemContent: string | undefined;

	/** Set the model ID for logging purposes. */
	protected _modelId = "";

	/** Accumulated token usage from the API response. */
	protected _usage: TokenUsage | null = null;

	constructor(modelId: string) {
		this._modelId = modelId;
	}

	/**
	 * Convert VS Code chat messages to specific api message format.
	 * @param messages The VS Code chat messages to convert.
	 * @param modelConfig Config for special model.
	 * @returns Specific api messages array.
	 */
	abstract convertMessages(
		messages: readonly LanguageModelChatRequestMessage[],
		modelConfig: { includeReasoningInRequest: boolean }
	): TMessage[];

	/**
	 * Construct request body for Specific api
	 * @param rb Specific api Request body
	 * @param um Current Model Info
	 * @param options From VS Code
	 */
	abstract prepareRequestBody(
		rb: TRequestBody,
		um: HFModelItem | undefined,
		options?: ProvideLanguageModelChatResponseOptions
	): TRequestBody;

	/**
	 * Process specific api streaming response (JSON lines format).
	 * @param responseBody The readable stream body.
	 * @param progress Progress reporter for streamed parts.
	 * @param token Cancellation token.
	 */
	abstract processStreamingResponse(
		responseBody: ReadableStream<Uint8Array>,
		progress: Progress<LanguageModelResponsePart2>,
		token: CancellationToken
	): Promise<void>;

	/**
	 * Create a message stream for the specific API.
	 * @param model The model to use.
	 * @param systemPrompt The system prompt to use.
	 * @param messages The messages to send.
	 * @param baseUrl The base URL for the API.
	 * @param apiKey The API key to use.
	 * @returns An async iterable of text chunks.
	 */
	abstract createMessage(
		model: HFModelItem,
		systemPrompt: string,
		messages: { role: string; content: string }[],
		baseUrl: string,
		apiKey: string
	): AsyncGenerator<{ type: "text"; text: string }>;

	/**
	 * Try to emit a buffered tool call when a valid name and JSON arguments are available.
	 * @param index The tool call index from the stream.
	 * @param progress Progress reporter for parts.
	 */
	protected async tryEmitBufferedToolCall(
		index: number,
		progress: Progress<LanguageModelResponsePart2>
	): Promise<void> {
		const buf = this._toolCallBuffers.get(index);
		if (!buf) {
			return;
		}
		if (!buf.name) {
			return;
		}
		const canParse = tryParseJSONObject(buf.args);
		if (!canParse.ok) {
			return;
		}
		const id = buf.id ?? `call_${Math.random().toString(36).slice(2, 10)}`;
		let parameters = canParse.value;
		parameters = this.adjustReadFileParameters(buf.name, parameters);
		progress.report(new LanguageModelToolCallPart(id, buf.name, parameters));
		this._toolCallPartsEmitted = true;
		this._toolCallBuffers.delete(index);
		this._completedToolCallIndices.add(index);
	}

	/**
	 * Flush all buffered tool calls, optionally throwing if arguments are not valid JSON.
	 * @param progress Progress reporter for parts.
	 * @param throwOnInvalid If true, throw when a tool call has invalid JSON args.
	 */
	protected async flushToolCallBuffers(
		progress: Progress<LanguageModelResponsePart2>,
		throwOnInvalid: boolean
	): Promise<void> {
		if (this._toolCallBuffers.size === 0) {
			return;
		}
		for (const [idx, buf] of Array.from(this._toolCallBuffers.entries())) {
			// [FIX] Normalize empty args to "{}" for parameterless tool calls
			const argsText = buf.args.trim() || "{}";
			const parsed = tryParseJSONObject(argsText);
			if (!parsed.ok) {
				if (throwOnInvalid) {
					console.error("[OAI Compatible Model Provider] Invalid JSON for tool call", {
						idx,
						snippet: (buf.args || "").slice(0, 200),
					});
					throw new Error("Invalid JSON for tool call");
				}
				// When not throwing (e.g. on [DONE]), drop silently to reduce noise
				continue;
			}
			const id = buf.id ?? `call_${Math.random().toString(36).slice(2, 10)}`;
			const name = buf.name ?? "unknown_tool";
			let parameters = parsed.value;
			parameters = this.adjustReadFileParameters(name, parameters);
			progress.report(new LanguageModelToolCallPart(id, name, parameters));
			this._toolCallPartsEmitted = true;
			this._toolCallBuffers.delete(idx);
			this._completedToolCallIndices.add(idx);
		}
	}

	/**
	 * Adjust read_file tool parameters to default to reading configurable number of lines.
	 * @param toolName The name of the tool being called.
	 * @param parameters The tool parameters.
	 * @returns Adjusted parameters.
	 */
	protected adjustReadFileParameters(toolName: string, parameters: Record<string, unknown>): Record<string, unknown> {
		if (toolName !== "read_file") {
			return parameters;
		}
		const config = vscode.workspace.getConfiguration();
		const defaultLines = config.get<number>("oaicopilot.readFileLines", 0);
		if (defaultLines <= 0) {
			return parameters;
		}

		const startLine = typeof parameters.startLine === "number" ? parameters.startLine : 1;
		const endLine = typeof parameters.endLine === "number" ? parameters.endLine : startLine;
		if (endLine < startLine + defaultLines) {
			return { ...parameters, endLine: startLine + defaultLines };
		}
		return parameters;
	}

	/**
	 * Report to VS Code for ending thinking
	 * @param progress Progress reporter for parts
	 */
	protected reportEndThinking(progress: Progress<LanguageModelResponsePart2>) {
		if (!this._currentThinkingId) {
			return;
		}
		// Always clean up state after attempting to end the thinking sequence
		try {
			this.flushThinkingBuffer(progress);
			// End the current thinking sequence with empty content and same ID
			progress.report(new LanguageModelThinkingPart("", this._currentThinkingId));
		} catch (e) {
			console.error("[OAI Compatible Model Provider] Failed to end thinking sequence:", e);
		}
		this._currentThinkingId = null;
		// Clear thinking buffer and timer since sequence ended
		this._thinkingBuffer = "";
		if (this._thinkingFlushTimer) {
			clearTimeout(this._thinkingFlushTimer);
			this._thinkingFlushTimer = null;
		}
	}

	/**
	 * Generate a unique thinking ID based on request start time and random suffix
	 */
	protected generateThinkingId(): string {
		return `thinking_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
	}

	/**
	 * Buffer and schedule a flush for thinking content.
	 * @param text The thinking text to buffer
	 * @param progress Progress reporter for parts
	 */
	protected bufferThinkingContent(text: string, progress: Progress<LanguageModelResponsePart2>): void {
		this._hasEmittedThinking = true;
		// Generate thinking ID if not provided by the model
		if (!this._currentThinkingId) {
			this._currentThinkingId = this.generateThinkingId();
		}

		// Append to thinking buffer
		this._thinkingBuffer += text;

		// Schedule flush with 100ms delay
		if (!this._thinkingFlushTimer) {
			this._thinkingFlushTimer = setTimeout(() => {
				this.flushThinkingBuffer(progress);
			}, 100);
		}
	}

	/**
	 * Flush the thinking buffer to the progress reporter.
	 * @param progress Progress reporter for parts.
	 */
	protected flushThinkingBuffer(progress: Progress<LanguageModelResponsePart2>): void {
		// Always clear existing timer first
		if (this._thinkingFlushTimer) {
			clearTimeout(this._thinkingFlushTimer);
			this._thinkingFlushTimer = null;
		}

		// Flush current buffer if we have content
		if (this._thinkingBuffer && this._currentThinkingId) {
			const text = this._thinkingBuffer;
			this._thinkingBuffer = "";
			progress.report(new LanguageModelThinkingPart(text, this._currentThinkingId));
		}
	}

	/**
	 * Prepare headers for API request.
	 * @param apiKey The API key to use.
	 * @param apiMode The apiMode (affects header format).
	 * @param customHeaders Optional custom headers from model config.
	 * @returns Headers object.
	 */
	public static prepareHeaders(
		apiKey: string,
		apiMode: string,
		customHeaders?: Record<string, string>
	): Record<string, string> {
		const headers: Record<string, string> = {
			"Content-Type": "application/json",
			"User-Agent": VersionManager.getUserAgent(),
		};

		// Provider-specific header formats
		if (apiMode === "anthropic") {
			headers["x-api-key"] = apiKey;
			headers["anthropic-version"] = "2023-06-01";
		} else if (apiMode === "ollama" && apiKey !== "ollama") {
			headers["Authorization"] = `Bearer ${apiKey}`;
		} else if (apiMode === "gemini") {
			headers["x-goog-api-key"] = apiKey;
			headers["Accept"] = "text/event-stream";
		} else {
			headers["Authorization"] = `Bearer ${apiKey}`;
		}

		// Merge custom headers
		if (customHeaders) {
			return { ...headers, ...customHeaders };
		}

		return headers;
	}

	/**
	 * Mark that tool call parts have been emitted for this response (used by the XML tool-call gate).
	 * Call from API implementations that report LanguageModelToolCallPart directly (Ollama, Gemini).
	 */
	protected markToolCallPartsEmitted(): void {
		this._toolCallPartsEmitted = true;
	}

	/**
	 * Configure the per-model XML tool-call detection tags.
	 * When a non-empty list is set, responses that start with a configured opening tag
	 * and end with the matching closing tag trigger a re-request instead of being displayed.
	 * @param tags The configured tag names (without angle brackets), or undefined to disable.
	 */
	public setXmlToolCallTags(tags: string[] | undefined): void {
		this._xmlToolCallTags = (tags ?? []).map((t) => (t ?? "").trim()).filter((t) => t.length > 0);
	}

	/** Escape a string for safe use inside a RegExp. */
	private escapeRegExp(text: string): string {
		return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
	}

	/**
	 * Single entry point for streaming assistant text. When XML tool-call tags are configured,
	 * text is buffered (instead of being streamed) until it can be decided whether the whole
	 * response is an XML tool call. Otherwise behaves like emitAssistantTextDirect().
	 * @param text The streamed text chunk.
	 * @param progress Progress reporter for parts.
	 */
	protected emitAssistantText(input: string, progress: Progress<LanguageModelResponsePart2>): void {
		if (!input) {
			return;
		}
		if (this._xmlToolCallTags.length === 0 || this._xmlToolCallGateResolved) {
			this.emitAssistantTextDirect(input, progress);
			return;
		}

		this._xmlToolCallTextBuffer += input;
		this._hasEmittedAssistantText = true;
		this._hasEmittedText = true;

		// Already confirmed as an XML tool-call response: keep buffering until stream end.
		if (this._xmlToolCallBuffering) {
			return;
		}

		const trimmed = this._xmlToolCallTextBuffer.replace(/^\s+/, "");

		// Check whether the (whitespace-trimmed) response starts with a configured opening tag.
		for (const tag of this._xmlToolCallTags) {
			const re = new RegExp(`^<\\s*${this.escapeRegExp(tag)}(?:[\\s>]|$)`, "i");
			if (re.test(trimmed)) {
				this._xmlToolCallBuffering = true;
				this._xmlToolCallMatchedTag = tag;
				return;
			}
		}

		// Still undecided when the buffer is only whitespace and/or a partial tag prefix split
		// across chunks (e.g. "<", "<too"). Keep buffering in that case.
		if (trimmed.length === 0) {
			return;
		}
		const partial = /^<\s*([A-Za-z0-9_.:-]*)$/.exec(trimmed);
		if (partial) {
			const prefix = partial[1].toLowerCase();
			if (this._xmlToolCallTags.some((tag) => tag.toLowerCase().startsWith(prefix))) {
				return;
			}
		}

		// Response does not start with a configured tag: flush everything as regular text.
		this.flushXmlToolCallBuffer(progress);
	}

	/**
	 * Flush the XML tool-call text buffer as regular text and resolve the gate.
	 * @param progress Progress reporter for parts.
	 */
	protected flushXmlToolCallBuffer(progress: Progress<LanguageModelResponsePart2>): void {
		this._xmlToolCallGateResolved = true;
		this._xmlToolCallBuffering = false;
		this._xmlToolCallMatchedTag = null;
		const text = this._xmlToolCallTextBuffer;
		this._xmlToolCallTextBuffer = "";
		if (text) {
			this.emitAssistantTextDirect(text, progress);
		}
	}

	/**
	 * Finalize the XML tool-call gate at end of stream. When the buffered response started with
	 * a configured opening tag and ends with the matching closing tag (and no structured tool
	 * calls were emitted), throws an error tagged with XML_TOOL_CALL_DETECTED to trigger a re-request.
	 * Otherwise flushes the buffered text as regular text.
	 * @param progress Progress reporter for parts.
	 */
	protected finalizeXmlToolCallGate(progress: Progress<LanguageModelResponsePart2>): void {
		if (this._xmlToolCallTags.length === 0 || this._xmlToolCallGateResolved) {
			return;
		}
		const text = this._xmlToolCallTextBuffer;
		const tag = this._xmlToolCallMatchedTag;
		const closed =
			this._xmlToolCallBuffering &&
			tag !== null &&
			text.trim().toLowerCase().endsWith(`</${tag.toLowerCase()}>`);

		if (closed && !this._toolCallPartsEmitted) {
			this._xmlToolCallTextBuffer = "";
			this._xmlToolCallBuffering = false;
			this._xmlToolCallGateResolved = true;
			logger.info("xmlToolCall.detected", { modelId: this._modelId, tag });
			throw new Error(`${XML_TOOL_CALL_DETECTED}: ${tag}`);
		}

		// Not a complete XML tool-call response (or tool calls were emitted): display as text.
		this.flushXmlToolCallBuffer(progress);
	}

	/**
	 * Emit assistant text through the existing XML think-block / text path (no gate).
	 * @param input The text to emit.
	 * @param progress Progress reporter for parts.
	 */
	protected emitAssistantTextDirect(input: string, progress: Progress<LanguageModelResponsePart2>): void {
		if (!input) {
			return;
		}
		// Process XML think blocks or text content (mutually exclusive)
		const xmlRes = this.processXmlThinkBlocks(input, progress);
		if (xmlRes.emittedAny) {
			return;
		}
		// If there's an active thinking sequence, end it first
		this.reportEndThinking(progress);

		// Only process text content if no XML think blocks were emitted
		const res = this.processTextContent(input, progress);
		if (res.emittedAny) {
			this._hasEmittedAssistantText = true;
			this._hasEmittedText = true;
		}
	}

	/**
	 * Process streamed text content for inline tool-call control tokens and emit text/tool calls.
	 * Returns which parts were emitted for logging/flow control.
	 */
	protected processTextContent(input: string, progress: Progress<LanguageModelResponsePart2>): { emittedAny: boolean } {
		let emittedAny = false;

		// Emit any visible text
		const textToEmit = input;
		if (textToEmit && textToEmit.length > 0) {
			progress.report(new vscode.LanguageModelTextPart(textToEmit));
			emittedAny = true;
		}

		return { emittedAny };
	}

	/**
	 * Process streamed text content for XML think blocks and buffer thinking content.
	 * Returns whether any XML think tags were processed (preventing text fallback).
	 */
	protected processXmlThinkBlocks(
		input: string,
		progress: Progress<LanguageModelResponsePart2>
	): { emittedAny: boolean } {
		// If we've already attempted detection and found no THINK_START, skip processing
		if (this._xmlThinkDetectionAttempted && !this._xmlThinkActive) {
			return { emittedAny: false };
		}

		const THINK_START = "<think>";
		const THINK_END = "</think>";

		let data = input;
		let emittedAny = false;

		while (data.length > 0) {
			if (!this._xmlThinkActive) {
				// Look for think start tag
				const startIdx = data.indexOf(THINK_START);
				if (startIdx === -1) {
					// No think start found, mark detection as attempted and skip future processing
					this._xmlThinkDetectionAttempted = true;
					data = "";
					break;
				}

				// Found think start tag - mark that we processed XML tags
				emittedAny = true;
				this._xmlThinkActive = true;

				// Skip the start tag and continue processing
				data = data.slice(startIdx + THINK_START.length);
				continue;
			}

			// We are inside a think block, look for end tag
			const endIdx = data.indexOf(THINK_END);
			if (endIdx === -1) {
				this.bufferThinkingContent(data, progress);
				emittedAny = true;
				data = "";
				break;
			}

			// Found end tag, buffer final thinking content before the end tag
			const thinkContent = data.slice(0, endIdx);
			this.bufferThinkingContent(thinkContent, progress);

			// Mark end tag as processed and reset state
			emittedAny = true;
			this._xmlThinkActive = false;
			data = data.slice(endIdx + THINK_END.length);
		}

		return { emittedAny };
	}

	/**
	 * Report accumulated token usage as a LanguageModelDataPart so VS Code
	 * can display usage stats in the Context Window widget.
	 */
	protected reportUsage(progress: Progress<LanguageModelResponsePart2>): void {
		if (!this._usage) {
			return;
		}
		logger.info("usage.report", { modelId: this._modelId, usage: this._usage });
		try {
			const bytes = new TextEncoder().encode(JSON.stringify(this._usage));
			progress.report(new vscode.LanguageModelDataPart(bytes, CustomDataPartMimeTypes.Usage));
		} catch (e) {
			logger.error("usage.report.error", { modelId: this._modelId, error: e instanceof Error ? e.message : String(e) });
		}
	}
}
