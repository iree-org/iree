// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/normalizer/regex_replace.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/regex/compile.h"
#include "iree/tokenizer/regex/exec.h"

// Normalizer struct. Content data follows immediately after this struct.
typedef struct iree_tokenizer_normalizer_regex_replace_t {
  iree_tokenizer_normalizer_t base;
  iree_allocator_t allocator;
  iree_tokenizer_regex_dfa_t dfa;
  iree_tokenizer_regex_stride_t* stride;
  uint8_t* dfa_data;
  uint8_t content_length;
  // Trailing data: [content_data]
} iree_tokenizer_normalizer_regex_replace_t;

// State structure. Uses inline callback processing like split.c.
typedef struct iree_tokenizer_normalizer_regex_replace_state_t {
  iree_tokenizer_normalizer_state_t base;

  // Position tracking (all absolute byte offsets).
  // Total bytes consumed from the caller.
  iree_host_size_t bytes_processed;
  // Bytes committed to output stream.
  iree_host_size_t output_position;
  // Total bytes fed to regex. Below bytes_processed after the regex was reset
  // to resume inside the held bytes, which are fed again before more input.
  iree_host_size_t scan_position;

  // Consumed bytes that are not emitted yet: held[0] is at held_start and the
  // last byte at bytes_processed - 1.
  uint8_t held[IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE];
  iree_host_size_t held_start;

  // Pending match: when we've consumed a match's input but haven't finished
  // emitting its replacement content. This happens when output buffer fills
  // mid-replacement.
  // End of match needing content emission.
  iree_host_size_t pending_match_end;
  // True if content emission is pending.
  bool has_pending_match;

  // Partial content emission (when output smaller than content).
  uint8_t content_emitted;

  // Cached from normalizer for hot path.
  const uint8_t* content;
  uint8_t content_length;

  // Set after finalize's regex phase completes.
  bool finalize_done;

  // Regex execution state.
  iree_tokenizer_regex_exec_state_t regex_state;
} iree_tokenizer_normalizer_regex_replace_state_t;

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_normalizer_regex_replace_vtable;

iree_status_t iree_tokenizer_normalizer_regex_replace_allocate(
    iree_string_view_t pattern, iree_string_view_t content,
    iree_allocator_t allocator, iree_tokenizer_normalizer_t** out_normalizer) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_normalizer);
  *out_normalizer = NULL;

  // Validate inputs before any allocations.
  if (pattern.size == 0) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "regex replace normalizer requires non-empty "
                             "pattern"));
  }
  if (content.size > IREE_TOKENIZER_REGEX_REPLACE_MAX_CONTENT) {
    IREE_RETURN_AND_END_ZONE(
        z0,
        iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "regex replace content exceeds maximum length (%" PRIhsz " > %d)",
            content.size, IREE_TOKENIZER_REGEX_REPLACE_MAX_CONTENT));
  }

  // Calculate total allocation size.
  iree_host_size_t total_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(
              iree_sizeof_struct(iree_tokenizer_normalizer_regex_replace_t),
              &total_size, IREE_STRUCT_FIELD(content.size, uint8_t, NULL)));

  // Compile regex pattern (first allocation — status chaining from here).
  iree_tokenizer_regex_dfa_t dfa = {0};
  uint8_t* dfa_data = NULL;
  iree_tokenizer_regex_stride_t* stride = NULL;
  iree_tokenizer_normalizer_regex_replace_t* normalizer = NULL;

  iree_tokenizer_regex_compile_error_t compile_error;
  iree_status_t status = iree_tokenizer_regex_compile_and_load(
      pattern, IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, allocator, &dfa,
      &dfa_data, &compile_error);
  if (!iree_status_is_ok(status) && compile_error.message[0] != '\0') {
    status =
        iree_status_annotate_f(status, "regex compile error at %zu: %s",
                               compile_error.position, compile_error.message);
  }

  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_regex_stride_allocate(&dfa, allocator, &stride);
  }

  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, total_size, (void**)&normalizer);
  }

  if (iree_status_is_ok(status)) {
    iree_tokenizer_normalizer_initialize(
        &normalizer->base, &iree_tokenizer_normalizer_regex_replace_vtable,
        sizeof(iree_tokenizer_normalizer_regex_replace_state_t));
    normalizer->allocator = allocator;
    normalizer->dfa = dfa;
    normalizer->stride = stride;
    normalizer->dfa_data = dfa_data;
    normalizer->content_length = (uint8_t)content.size;
    if (content.size > 0) {
      memcpy((uint8_t*)(normalizer + 1), content.data, content.size);
    }
    *out_normalizer = &normalizer->base;
  } else {
    iree_tokenizer_regex_stride_free(stride, allocator);
    iree_allocator_free(allocator, dfa_data);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

static inline const uint8_t* iree_tokenizer_normalizer_regex_replace_content(
    const iree_tokenizer_normalizer_regex_replace_t* normalizer) {
  return (const uint8_t*)(normalizer + 1);
}

static void iree_tokenizer_normalizer_regex_replace_destroy(
    iree_tokenizer_normalizer_t* normalizer) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_normalizer_regex_replace_t* self =
      (iree_tokenizer_normalizer_regex_replace_t*)normalizer;
  iree_allocator_t allocator = self->allocator;
  if (self->stride) {
    iree_tokenizer_regex_stride_free(self->stride, allocator);
  }
  if (self->dfa_data) {
    iree_allocator_free(allocator, self->dfa_data);
  }
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

// Resets |state| to the start of a new segment.
static void iree_tokenizer_normalizer_regex_replace_state_reset(
    iree_tokenizer_normalizer_regex_replace_state_t* state,
    const iree_tokenizer_regex_dfa_t* dfa) {
  state->bytes_processed = 0;
  state->output_position = 0;
  state->scan_position = 0;
  state->held_start = 0;
  state->pending_match_end = 0;
  state->has_pending_match = false;
  state->content_emitted = 0;
  state->finalize_done = false;
  iree_tokenizer_regex_exec_initialize(&state->regex_state, dfa);
}

static iree_status_t iree_tokenizer_normalizer_regex_replace_state_initialize(
    const iree_tokenizer_normalizer_t* normalizer, void* storage,
    iree_tokenizer_normalizer_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_normalizer_regex_replace_t* self =
      (const iree_tokenizer_normalizer_regex_replace_t*)normalizer;
  iree_tokenizer_normalizer_regex_replace_state_t* state =
      (iree_tokenizer_normalizer_regex_replace_state_t*)storage;

  memset(state, 0, sizeof(*state));
  state->base.normalizer = normalizer;
  state->content = iree_tokenizer_normalizer_regex_replace_content(self);
  state->content_length = self->content_length;
  iree_tokenizer_regex_exec_initialize(&state->regex_state, &self->dfa);

  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_normalizer_regex_replace_state_deinitialize(
    iree_tokenizer_normalizer_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

// Callback context for inline match processing.
typedef struct iree_tokenizer_regex_replace_context_t {
  // Input/output pointers. Bytes before chunk_base come from held, which
  // starts at held_start.
  const uint8_t* input_base;
  iree_host_size_t chunk_base;
  const uint8_t* held;
  iree_host_size_t held_start;
  uint8_t** out_ptr;
  uint8_t* out_end;

  // Mutable state (updated per-match on successful emit).
  iree_host_size_t output_position;
  uint8_t content_emitted;

  // Pending match: set when we start emitting content but can't finish.
  // output_position stays at match.start; pending_match_end records match.end.
  iree_host_size_t pending_match_end;
  bool has_pending_match;

  // Immutable config.
  const uint8_t* content;
  uint8_t content_length;
} iree_tokenizer_regex_replace_context_t;

// Emits bytes that aren't part of a match (passthrough) up to
// |target_position| or until the output is full.
static iree_status_t iree_tokenizer_regex_replace_emit_passthrough(
    iree_tokenizer_regex_replace_context_t* context,
    iree_host_size_t target_position) {
  while (context->output_position < target_position &&
         *context->out_ptr < context->out_end) {
    const uint8_t* source = NULL;
    iree_host_size_t source_end = target_position;
    if (context->output_position < context->chunk_base) {
      if (context->output_position < context->held_start) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "regex replace passthrough at %" PRIhsz
                                " precedes the held bytes at %" PRIhsz,
                                context->output_position, context->held_start);
      }
      source = context->held + (context->output_position - context->held_start);
      if (source_end > context->chunk_base) source_end = context->chunk_base;
    } else {
      source = context->input_base +
               (context->output_position - context->chunk_base);
    }
    iree_host_size_t to_write = source_end - context->output_position;
    iree_host_size_t output_available =
        (iree_host_size_t)(context->out_end - *context->out_ptr);
    if (to_write > output_available) to_write = output_available;
    memcpy(*context->out_ptr, source, to_write);
    *context->out_ptr += to_write;
    context->output_position += to_write;
  }
  return iree_ok_status();
}

// Emits replacement content. Returns true if all content was emitted.
static bool iree_tokenizer_regex_replace_emit_content(
    iree_tokenizer_regex_replace_context_t* context) {
  if (context->content_length == 0) {
    return true;
  }
  iree_host_size_t output_available =
      (iree_host_size_t)(context->out_end - *context->out_ptr);
  iree_host_size_t remaining =
      context->content_length - context->content_emitted;
  iree_host_size_t to_write =
      remaining < output_available ? remaining : output_available;
  if (to_write > 0) {
    memcpy(*context->out_ptr, context->content + context->content_emitted,
           to_write);
    *context->out_ptr += to_write;
    context->content_emitted += (uint8_t)to_write;
  }
  if (context->content_emitted >= context->content_length) {
    context->content_emitted = 0;
    return true;
  }
  return false;
}

// Inline callback: processes each match immediately.
// Emits passthrough bytes up to match start, then emits replacement content.
// Returns RESOURCE_EXHAUSTED if output buffer is full.
static iree_status_t iree_tokenizer_regex_replace_match_callback(
    void* user_data, iree_tokenizer_regex_match_t match) {
  iree_tokenizer_regex_replace_context_t* context =
      (iree_tokenizer_regex_replace_context_t*)user_data;

  // Emit passthrough bytes from output_position to match.start.
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_regex_replace_emit_passthrough(context, match.start));
  if (context->output_position < match.start) {
    return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
  }

  // Emit replacement content.
  if (!iree_tokenizer_regex_replace_emit_content(context)) {
    // Partial or no content written. Record the pending match so we can finish
    // emitting content and then advance to match.end on resume.
    // CRITICAL: Do NOT advance output_position here - it stays at match.start
    // so we know content emission is pending.
    context->has_pending_match = true;
    context->pending_match_end = match.end;
    return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
  }

  // Advance past matched region.
  context->output_position = match.end;
  return iree_ok_status();
}

// Keeps the consumed bytes from |hold_from| on in |state|->held, at most the
// last IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE of them. |consumed| are the
// bytes consumed from the input at |chunk_base|; earlier bytes come from the
// held bytes.
static void iree_tokenizer_regex_replace_hold(
    iree_tokenizer_normalizer_regex_replace_state_t* state,
    iree_host_size_t chunk_base, iree_string_view_t consumed,
    iree_host_size_t hold_from) {
  iree_host_size_t end = chunk_base + consumed.size;
  iree_host_size_t start =
      hold_from > state->held_start ? hold_from : state->held_start;
  if (end - start > sizeof(state->held)) start = end - sizeof(state->held);
  if (start < chunk_base) {
    iree_host_size_t from_held = chunk_base - start;
    memmove(state->held, state->held + (start - state->held_start), from_held);
    if (consumed.size > 0) {
      memcpy(state->held + from_held, consumed.data, consumed.size);
    }
  } else if (end > start) {
    memcpy(state->held, consumed.data + (start - chunk_base), end - start);
  }
  state->held_start = start;
}

// Returns the start of the character that contains |position|, so that the
// regex resumes on a character boundary when the output filled inside one.
// Bytes before |chunk_base| come from |state|->held, later ones up to |end|
// from |input|.
static iree_host_size_t iree_tokenizer_regex_replace_character_start(
    const iree_tokenizer_normalizer_regex_replace_state_t* state,
    const uint8_t* input, iree_host_size_t chunk_base, iree_host_size_t end,
    iree_host_size_t position) {
  for (iree_host_size_t start = position;
       start > state->held_start && position - start < 3;) {
    --start;
    uint8_t bytes[4] = {0};
    iree_host_size_t length = 0;
    for (; length < sizeof(bytes) && start + length < end; ++length) {
      iree_host_size_t offset = start + length;
      bytes[length] = offset < chunk_base
                          ? state->held[offset - state->held_start]
                          : input[offset - chunk_base];
    }
    if ((bytes[0] & 0xC0) == 0x80) continue;
    iree_host_size_t decoded = 0;
    iree_unicode_utf8_decode(iree_make_string_view((const char*)bytes, length),
                             &decoded);
    return start + decoded > position ? start : position;
  }
  return position;
}

static iree_status_t iree_tokenizer_normalizer_regex_replace_state_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  (void)flags;  // Regex replace handles boundaries via exec state.

  iree_tokenizer_normalizer_regex_replace_state_t* state =
      (iree_tokenizer_normalizer_regex_replace_state_t*)base_state;
  const iree_tokenizer_normalizer_regex_replace_t* normalizer =
      (const iree_tokenizer_normalizer_regex_replace_t*)base_state->normalizer;

  uint8_t* out_ptr = (uint8_t*)output.data;
  uint8_t* out_end = out_ptr + output.size;
  iree_host_size_t chunk_base = state->bytes_processed;

  *out_consumed = 0;
  *out_written = 0;

  if (input.size == 0 || output.size == 0) {
    return iree_ok_status();
  }

  // Resume partial content emission from previous call.
  if (state->has_pending_match) {
    // We have a pending match: content emission was interrupted.
    // content_emitted tracks how much was written; may be 0 if output was full.
    iree_host_size_t remaining = state->content_length - state->content_emitted;
    iree_host_size_t output_available = (iree_host_size_t)(out_end - out_ptr);
    iree_host_size_t to_write =
        remaining < output_available ? remaining : output_available;
    if (to_write > 0) {
      memcpy(out_ptr, state->content + state->content_emitted, to_write);
      out_ptr += to_write;
      state->content_emitted += (uint8_t)to_write;
    }
    if (state->content_emitted < state->content_length) {
      // Still more content to emit; output full.
      *out_written = (iree_host_size_t)(out_ptr - (uint8_t*)output.data);
      return iree_ok_status();
    }
    // Content fully emitted. Now advance output_position past the match.
    state->output_position = state->pending_match_end;
    state->content_emitted = 0;
    state->has_pending_match = false;
  }

  // Set up callback context.
  iree_tokenizer_regex_replace_context_t context = {
      .input_base = (const uint8_t*)input.data,
      .chunk_base = chunk_base,
      .held = state->held,
      .held_start = state->held_start,
      .out_ptr = &out_ptr,
      .out_end = out_end,
      .output_position = state->output_position,
      .content_emitted = 0,
      .pending_match_end = 0,
      .has_pending_match = false,
      .content = state->content,
      .content_length = state->content_length,
  };

  // Feed held bytes the regex was reset over, then the input; matches are
  // processed inline via callback.
  iree_status_t feed_status = iree_ok_status();
  if (state->scan_position < chunk_base) {
    feed_status = iree_tokenizer_regex_exec_feed(
        &normalizer->dfa, &state->regex_state,
        iree_make_string_view((const char*)state->held +
                                  (state->scan_position - state->held_start),
                              chunk_base - state->scan_position),
        state->scan_position, normalizer->stride,
        iree_tokenizer_regex_replace_match_callback, &context);
  }
  if (iree_status_is_ok(feed_status)) {
    feed_status = iree_tokenizer_regex_exec_feed(
        &normalizer->dfa, &state->regex_state, input, chunk_base,
        normalizer->stride, iree_tokenizer_regex_replace_match_callback,
        &context);
  }

  // Handle feed result.
  if (!iree_status_is_ok(feed_status) &&
      !iree_status_is_resource_exhausted(feed_status)) {
    return feed_status;
  }
  bool output_full = iree_status_is_resource_exhausted(feed_status);
  iree_status_ignore(feed_status);

  if (output_full) {
    // Output filled mid-chunk. Save state for resume.
    state->content_emitted = context.content_emitted;
    state->has_pending_match = context.has_pending_match;
    state->pending_match_end = context.pending_match_end;
  } else {
    // Normal case: all input was scanned. Emit passthrough up to confirmed end.
    // If regex is tracking a partial match, only emit up to match_start.
    iree_host_size_t confirmed_end = state->regex_state.in_match
                                         ? state->regex_state.match_start
                                         : chunk_base + input.size;
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_regex_replace_emit_passthrough(&context, confirmed_end));
    // Output filled during final passthrough: re-feed from output_position.
    output_full = context.output_position < confirmed_end;
  }
  state->output_position = context.output_position;

  // First byte that is neither emitted nor replaced by pending content.
  iree_host_size_t emit_start =
      state->has_pending_match
          ? state->pending_match_end
          : iree_tokenizer_regex_replace_character_start(
                state, (const uint8_t*)input.data, chunk_base,
                chunk_base + input.size, state->output_position);
  if (output_full) {
    // Reset regex for re-entry at emit_start. If a pending match's input has
    // been consumed but content emission was interrupted, this is after the
    // match. Bytes before this input are fed again from the held bytes.
    if (emit_start < state->held_start) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "regex replace resume position %" PRIhsz
                              " precedes the held bytes at %" PRIhsz,
                              emit_start, state->held_start);
    }
    iree_tokenizer_regex_exec_initialize(&state->regex_state, &normalizer->dfa);
    state->scan_position = emit_start;
    *out_consumed = emit_start > chunk_base ? emit_start - chunk_base : 0;
  } else {
    // All confirmed bytes emitted. Consume all input.
    state->scan_position = chunk_base + input.size;
    *out_consumed = input.size;
  }
  iree_tokenizer_regex_replace_hold(
      state, chunk_base, iree_make_string_view(input.data, *out_consumed),
      emit_start);
  state->bytes_processed = chunk_base + *out_consumed;

  *out_written = (iree_host_size_t)(out_ptr - (uint8_t*)output.data);
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_normalizer_regex_replace_state_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_normalizer_regex_replace_state_t* state =
      (iree_tokenizer_normalizer_regex_replace_state_t*)base_state;
  const iree_tokenizer_normalizer_regex_replace_t* normalizer =
      (const iree_tokenizer_normalizer_regex_replace_t*)base_state->normalizer;

  uint8_t* out_ptr = (uint8_t*)output.data;
  uint8_t* out_end = out_ptr + output.size;
  *out_written = 0;

  // Resume partial content emission from pending match.
  if (state->has_pending_match) {
    iree_host_size_t remaining = state->content_length - state->content_emitted;
    iree_host_size_t output_available = (iree_host_size_t)(out_end - out_ptr);
    iree_host_size_t to_write =
        remaining < output_available ? remaining : output_available;
    if (to_write > 0) {
      memcpy(out_ptr, state->content + state->content_emitted, to_write);
      out_ptr += to_write;
      state->content_emitted += (uint8_t)to_write;
    }
    if (state->content_emitted < state->content_length) {
      *out_written = (iree_host_size_t)(out_ptr - (uint8_t*)output.data);
      return iree_ok_status();
    }
    // Content fully emitted. Advance past the match.
    state->output_position = state->pending_match_end;
    state->content_emitted = 0;
    state->has_pending_match = false;
  }

  // Passthrough in finalize comes from the held bytes only.
  iree_tokenizer_regex_replace_context_t context = {
      .input_base = NULL,
      .chunk_base = state->bytes_processed,
      .held = state->held,
      .held_start = state->held_start,
      .out_ptr = &out_ptr,
      .out_end = out_end,
      .output_position = state->output_position,
      .content_emitted = 0,
      .pending_match_end = 0,
      .has_pending_match = false,
      .content = state->content,
      .content_length = state->content_length,
  };

  if (!state->finalize_done) {
    // Feed held bytes the regex was reset over, then finalize regex (may
    // produce final matches at end-of-input).
    iree_status_t finalize_status = iree_ok_status();
    if (state->scan_position < state->bytes_processed) {
      finalize_status = iree_tokenizer_regex_exec_feed(
          &normalizer->dfa, &state->regex_state,
          iree_make_string_view((const char*)state->held +
                                    (state->scan_position - state->held_start),
                                state->bytes_processed - state->scan_position),
          state->scan_position, normalizer->stride,
          iree_tokenizer_regex_replace_match_callback, &context);
    }
    if (iree_status_is_ok(finalize_status)) {
      finalize_status = iree_tokenizer_regex_exec_finalize(
          &normalizer->dfa, &state->regex_state, state->bytes_processed,
          iree_tokenizer_regex_replace_match_callback, &context);
    }

    if (iree_status_is_ok(finalize_status)) {
      state->finalize_done = true;
      state->scan_position = state->bytes_processed;
      state->output_position = context.output_position;
      state->content_emitted = context.content_emitted;
      state->has_pending_match = context.has_pending_match;
      state->pending_match_end = context.pending_match_end;
    } else if (iree_status_is_resource_exhausted(finalize_status)) {
      // Output full. Commit what we have and return for re-entry.
      state->output_position = context.output_position;
      state->content_emitted = context.content_emitted;
      state->has_pending_match = context.has_pending_match;
      state->pending_match_end = context.pending_match_end;
      iree_status_ignore(finalize_status);
      // Re-entry feeds the held bytes again from the first byte that is
      // neither emitted nor replaced by pending content, as later bytes can
      // still hold matches.
      iree_host_size_t emit_start =
          state->has_pending_match
              ? state->pending_match_end
              : iree_tokenizer_regex_replace_character_start(
                    state, NULL, state->bytes_processed, state->bytes_processed,
                    state->output_position);
      if (emit_start < state->held_start) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "regex replace resume position %" PRIhsz
                                " precedes the held bytes at %" PRIhsz,
                                emit_start, state->held_start);
      }
      iree_tokenizer_regex_exec_initialize(&state->regex_state,
                                           &normalizer->dfa);
      state->scan_position = emit_start;
      *out_written = (iree_host_size_t)(out_ptr - (uint8_t*)output.data);
      return iree_ok_status();
    } else {
      return finalize_status;
    }
  }

  // Emit trailing passthrough bytes that process() consumed but did not emit.
  if (state->output_position < state->bytes_processed) {
    context.output_position = state->output_position;
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_replace_emit_passthrough(
        &context, state->bytes_processed));
    state->output_position = context.output_position;
  }

  // Once everything is emitted, start over: the tokenizer finalizes before a
  // special token and then processes the text after it as a new segment.
  if (!state->has_pending_match &&
      state->output_position == state->bytes_processed) {
    iree_tokenizer_normalizer_regex_replace_state_reset(state,
                                                        &normalizer->dfa);
  }

  *out_written = (iree_host_size_t)(out_ptr - (uint8_t*)output.data);
  return iree_ok_status();
}

static bool iree_tokenizer_normalizer_regex_replace_state_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_normalizer_regex_replace_state_t* state =
      (const iree_tokenizer_normalizer_regex_replace_state_t*)base_state;
  if (state->has_pending_match || state->content_emitted > 0) return true;
  // Trailing passthrough gap: process() consumed bytes the regex DFA was
  // evaluating but couldn't emit. After finalize resolves the partial match,
  // the gap bytes are emitted from the held bytes.
  if (state->output_position < state->bytes_processed) return true;
  return false;
}

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_normalizer_regex_replace_vtable = {
        .destroy = iree_tokenizer_normalizer_regex_replace_destroy,
        .state_initialize =
            iree_tokenizer_normalizer_regex_replace_state_initialize,
        .state_deinitialize =
            iree_tokenizer_normalizer_regex_replace_state_deinitialize,
        .state_process = iree_tokenizer_normalizer_regex_replace_state_process,
        .state_finalize =
            iree_tokenizer_normalizer_regex_replace_state_finalize,
        .state_has_pending =
            iree_tokenizer_normalizer_regex_replace_state_has_pending,
};
