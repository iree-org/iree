// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Word cache and suffix handling for BPE tokenization.
//
// The word cache provides direct-mapped hash table memoization for
// previously-tokenized segments. This exploits Zipf's law: common words
// (the, a, is, etc.) appear frequently and can bypass the BPE merge
// computation entirely on cache hit.
//
// Suffix handling supports models like CLIP that use end-of-word suffixes
// (e.g., "</w>") to distinguish word-final vs word-internal tokens.

#include <string.h>

#include "iree/tokenizer/byte_level_tables.h"
#include "iree/tokenizer/model/bpe_internal.h"
#include "iree/tokenizer/vocab/vocab_merge_hash.h"
#include "iree/tokenizer/vocab/vocab_trie.h"

//===----------------------------------------------------------------------===//
// Word Cache Helpers
//===----------------------------------------------------------------------===//

// Attempts to serve a segment from the word cache. Returns true if the cache
// contained this segment AND all tokens were successfully emitted. Returns
// false on cache miss, oversized segments, or insufficient output capacity.
//
// When byte offsets are requested (cursor->offset_ptr != NULL), the cache is
// bypassed because it does not store per-token byte positions within segments.
bool iree_tokenizer_bpe_cache_lookup(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    iree_string_view_t segment, iree_tokenizer_bpe_output_cursor_t* cursor) {
  if (model->cache_capacity == 0) return false;
  if (cursor->offset_ptr) return false;
  if (segment.size > IREE_TOKENIZER_BPE_CACHE_MAX_KEY_BYTES) return false;

  uint32_t hash =
      iree_tokenizer_bpe_cache_hash((const uint8_t*)segment.data, segment.size);
  iree_tokenizer_bpe_cache_entry_t* cache =
      iree_tokenizer_bpe_state_cache(state, model);
  iree_tokenizer_bpe_cache_entry_t* entry =
      &cache[hash & model->cache_capacity_mask];

  if (entry->key_hash != hash || entry->key_length != (uint16_t)segment.size ||
      memcmp(entry->key, segment.data, segment.size) != 0) {
    return false;
  }

  // Verify capacity before emitting to avoid partial emission.
  if (cursor->remaining < entry->token_count) return false;
  for (uint16_t t = 0; t < entry->token_count; ++t) {
    iree_tokenizer_bpe_emit_and_track(state, cursor, entry->tokens[t], 0,
                                      (uint32_t)segment.size);
  }
  return true;
}

// Populates a word cache entry from the backtrack stack after encoding.
// Silently skipped when the segment or token count exceeds cache limits.
void iree_tokenizer_bpe_cache_populate(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    iree_string_view_t segment,
    const iree_tokenizer_bpe_backtrack_entry_t* stack,
    iree_host_size_t token_count) {
  if (model->cache_capacity == 0) return;
  if (segment.size > IREE_TOKENIZER_BPE_CACHE_MAX_KEY_BYTES) return;
  if (token_count > IREE_TOKENIZER_BPE_CACHE_MAX_TOKENS) return;

  uint32_t hash =
      iree_tokenizer_bpe_cache_hash((const uint8_t*)segment.data, segment.size);
  iree_tokenizer_bpe_cache_entry_t* cache =
      iree_tokenizer_bpe_state_cache(state, model);
  iree_tokenizer_bpe_cache_entry_t* entry =
      &cache[hash & model->cache_capacity_mask];

  entry->key_hash = hash;
  entry->key_length = (uint16_t)segment.size;
  entry->token_count = (uint16_t)token_count;
  memcpy(entry->key, segment.data, segment.size);
  for (iree_host_size_t i = 0; i < token_count; ++i) {
    entry->tokens[i] = stack[i].token_id;
  }
}

//===----------------------------------------------------------------------===//
// Trie Helpers with ByteLevel Support
//===----------------------------------------------------------------------===//

// Helper: walks segment bytes through trie cursor with ByteLevel support.
// Returns true if all bytes were successfully advanced, false otherwise.
static bool iree_tokenizer_bpe_trie_walk_segment_bytes(
    const iree_tokenizer_bpe_model_t* model,
    iree_tokenizer_trie_cursor_t* cursor, const uint8_t* data,
    iree_host_size_t length) {
  const bool byte_level =
      iree_all_bits_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);

  for (iree_host_size_t i = 0; i < length; ++i) {
    uint8_t byte = data[i];
    if (!byte_level || (byte >= 0x21 && byte <= 0x7E)) {
      // Non-ByteLevel or printable ASCII: identity mapping (single UTF-8 byte).
      if (!iree_tokenizer_trie_cursor_advance(cursor, byte)) {
        return false;
      }
    } else {
      // ByteLevel with non-printable or high byte: use pre-computed UTF-8.
      const iree_tokenizer_byte_level_utf8_t* utf8 =
          &iree_tokenizer_byte_level_utf8[byte];
      if (!iree_tokenizer_trie_cursor_advance(cursor, utf8->bytes[0])) {
        return false;
      }
      if (utf8->length == 2 &&
          !iree_tokenizer_trie_cursor_advance(cursor, utf8->bytes[1])) {
        return false;
      }
    }
  }
  return true;
}

// Checks if segment (with ByteLevel transformation) + suffix (raw) matches a
// token. The segment bytes are transformed via the ByteLevel lookup table when
// applicable, while suffix bytes are walked directly since suffixes like "</w>"
// are already raw UTF-8 in the vocabulary.
//
// This is used for models with end_of_word_suffix to efficiently check if the
// entire segment plus suffix matches a single vocabulary token, without
// allocating a buffer to concatenate them.
//
// Returns the token ID and total length (segment.size + suffix.size), or -1
// and 0 if no exact match at the final position.
void iree_tokenizer_bpe_trie_longest_match_with_suffix(
    const iree_tokenizer_bpe_model_t* model, iree_string_view_t segment,
    iree_string_view_t suffix, int32_t* out_token_id,
    iree_host_size_t* out_length) {
  *out_token_id = -1;
  *out_length = 0;

  iree_tokenizer_trie_cursor_t cursor;
  iree_tokenizer_trie_cursor_reset(&cursor, model->trie);

  // Phase 1: Walk segment bytes with ByteLevel transformation.
  if (!iree_tokenizer_bpe_trie_walk_segment_bytes(
          model, &cursor, (const uint8_t*)segment.data, segment.size)) {
    return;  // No match possible.
  }

  // Phase 2: Walk suffix bytes directly (no transformation - suffix is raw
  // UTF-8).
  for (iree_host_size_t i = 0; i < suffix.size; ++i) {
    if (!iree_tokenizer_trie_cursor_advance(&cursor, (uint8_t)suffix.data[i])) {
      return;  // No match with suffix.
    }
  }

  // Check for token at segment+suffix boundary.
  int32_t token_id = iree_tokenizer_trie_cursor_token_id(&cursor);
  if (token_id >= 0) {
    *out_token_id = token_id;
    *out_length = segment.size + suffix.size;
  }
}

// Finds the longest token in the trie with ByteLevel transformation applied.
// Unlike iree_tokenizer_bpe_trie_longest_match() which walks raw bytes, this
// function transforms segment bytes via the ByteLevel lookup table when the
// BYTE_LEVEL_INPUT flag is set.
//
// Used for IGNORE_MERGES mode where we need longest-match vocab lookup but
// still need to respect ByteLevel byte-to-character mapping.
void iree_tokenizer_bpe_trie_longest_match_byte_level(
    const iree_tokenizer_bpe_model_t* model, iree_string_view_t segment,
    int32_t* out_token_id, iree_host_size_t* out_length) {
  *out_token_id = -1;
  *out_length = 0;

  iree_tokenizer_trie_cursor_t cursor;
  iree_tokenizer_trie_cursor_reset(&cursor, model->trie);

  const bool byte_level =
      iree_all_bits_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);

  for (iree_host_size_t i = 0; i < segment.size; ++i) {
    uint8_t byte = (uint8_t)segment.data[i];
    bool advanced = false;

    if (!byte_level || (byte >= 0x21 && byte <= 0x7E)) {
      // Non-ByteLevel or printable ASCII: identity mapping.
      advanced = iree_tokenizer_trie_cursor_advance(&cursor, byte);
    } else {
      // ByteLevel with non-printable or high byte: use pre-computed UTF-8.
      const iree_tokenizer_byte_level_utf8_t* utf8 =
          &iree_tokenizer_byte_level_utf8[byte];
      advanced = iree_tokenizer_trie_cursor_advance(&cursor, utf8->bytes[0]);
      if (advanced && utf8->length == 2) {
        advanced = iree_tokenizer_trie_cursor_advance(&cursor, utf8->bytes[1]);
      }
    }

    if (!advanced) break;  // No more matches possible.

    int32_t token_id = iree_tokenizer_trie_cursor_token_id(&cursor);
    if (token_id >= 0) {
      // Found a token ending here - remember it (greedy longest match).
      *out_token_id = token_id;
      *out_length = i + 1;
    }
  }
}

//===----------------------------------------------------------------------===//
// End-of-Word Suffix Handling
//===----------------------------------------------------------------------===//

// Applies the end-of-word suffix to the sliding window. Called during FLUSH
// phase when the BYTE_LOOP path was used for long segments
// (> max_backtrack_segment_bytes).
//
// This handles models with end_of_word_suffix (like CLIP's "</w>") that need
// the final token replaced with its suffixed version. The algorithm:
//   1. Find the suffixed version of the last window token via trie lookup.
//   2. Repeatedly merge with previous window tokens while merges exist.
//
// Example with segment "test" and suffix "</w>":
//   Window before: [t, e, s, t]
//   After suffix lookup: [t, e, s, t</w>]
//   After merges: [test</w>] (if merge chain exists)
void iree_tokenizer_bpe_apply_suffix_to_last_window_token(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    iree_string_view_t segment) {
  if (state->window.count == 0) return;

  iree_tokenizer_bpe_window_token_t* last_token =
      iree_tokenizer_bpe_window_at(state, model, state->window.count - 1);

  // Find the suffixed version of the last token via trie lookup.
  iree_tokenizer_trie_cursor_t cursor;
  iree_tokenizer_trie_cursor_reset(&cursor, model->trie);

  const uint8_t* last_token_start =
      (const uint8_t*)segment.data + last_token->start_byte;
  iree_host_size_t last_token_length =
      last_token->end_byte - last_token->start_byte;

  if (!iree_tokenizer_bpe_trie_walk_segment_bytes(
          model, &cursor, last_token_start, last_token_length)) {
    return;  // Last token bytes don't match trie (shouldn't happen).
  }

  // Walk suffix bytes. Suffix is raw (not ByteLevel transformed).
  for (iree_host_size_t i = 0; i < model->end_of_word_suffix_length; ++i) {
    if (!iree_tokenizer_trie_cursor_advance(
            &cursor, (uint8_t)model->end_of_word_suffix[i])) {
      return;  // No suffixed token exists.
    }
  }

  int32_t suffixed_last_token_id = iree_tokenizer_trie_cursor_token_id(&cursor);
  if (suffixed_last_token_id < 0) {
    return;  // No suffixed version of last token.
  }

  // Replace the last token with its suffixed version.
  last_token->token_id = suffixed_last_token_id;

  // Repeatedly merge with previous tokens while merges exist.
  // This handles cases where suffix enables new merge chains.
  while (state->window.count >= 2) {
    iree_tokenizer_bpe_window_token_t* prev_token =
        iree_tokenizer_bpe_window_at(state, model, state->window.count - 2);
    iree_tokenizer_bpe_window_token_t* curr_token =
        iree_tokenizer_bpe_window_at(state, model, state->window.count - 1);

    iree_tokenizer_merge_hash_result_t merge =
        iree_tokenizer_vocab_merge_hash_lookup(
            model->merge_hash, prev_token->token_id, curr_token->token_id);
    if (!iree_tokenizer_merge_hash_result_is_valid(merge)) {
      break;  // No merge possible, done.
    }

    // Merge found! Combine tokens: update prev with merged result, remove curr.
    prev_token->token_id = merge.result_id;
    prev_token->end_byte = curr_token->end_byte;
    state->window.count--;
  }
}
