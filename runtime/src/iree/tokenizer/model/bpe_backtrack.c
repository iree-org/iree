// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// BPE backtracking algorithm for O(n) tokenization of segments.
//
// This file contains the backtracking path for BPE encoding:
// - Cached pair validation to check if two tokens can appear adjacent
// - The main backtracking encode algorithm

#include "iree/base/internal/math.h"
#include "iree/tokenizer/byte_level_tables.h"
#include "iree/tokenizer/model/bpe_internal.h"
#include "iree/tokenizer/vocab/vocab_merge_hash.h"
#include "iree/tokenizer/vocab/vocab_trie.h"

//===----------------------------------------------------------------------===//
// BPE Backtracking: Pair Validation
//===----------------------------------------------------------------------===//

// Returns true if |right| can follow |left| in a BPE encoding. Results are
// memoized: the same pairs recur across segments.
static inline bool iree_tokenizer_bpe_is_valid_token_pair(
    const iree_tokenizer_bpe_model_t* model,
    iree_tokenizer_bpe_pair_cache_entry_t* pair_cache, uint32_t left,
    uint32_t right) {
  iree_tokenizer_bpe_pair_cache_entry_t* entry =
      &pair_cache[iree_tokenizer_bpe_pair_cache_index(
          left, right, (uint32_t)(model->pair_cache_capacity - 1))];
  if (entry->token1 != left ||
      (entry->token2 & IREE_TOKENIZER_BPE_PAIR_CACHE_TOKEN_MASK) != right) {
    const bool valid =
        iree_tokenizer_bpe_is_boundary_stable(model, left, right, UINT32_MAX);
    entry->token1 = left;
    entry->token2 =
        right | (valid ? IREE_TOKENIZER_BPE_PAIR_CACHE_VALID_BIT : 0);
  }
  return (entry->token2 & IREE_TOKENIZER_BPE_PAIR_CACHE_VALID_BIT) != 0;
}

// Computes how many raw input bytes a token covers starting at a given
// position. For non-ByteLevel mode: equals the token's text length. For
// ByteLevel mode: walks raw bytes, accumulating their UTF-8 byte lengths, until
// reaching the token's text length.
static iree_host_size_t iree_tokenizer_bpe_token_raw_length(
    const iree_tokenizer_bpe_model_t* model, uint32_t token_id,
    const uint8_t* segment_data, iree_host_size_t start_position) {
  iree_string_view_t token_text =
      iree_tokenizer_vocab_token_text(model->vocab, (int32_t)token_id);

  if (!iree_all_bits_set(model->flags,
                         IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT)) {
    return token_text.size;
  }

  // ByteLevel: each raw byte produces 1-2 UTF-8 bytes. Walk raw bytes until
  // accumulated UTF-8 length reaches the token text length.
  // Printable ASCII (0x21-0x7E) maps identity (1 UTF-8 byte per raw byte);
  // all other bytes map to codepoints >= 0x80 (2 UTF-8 bytes per raw byte).
  iree_host_size_t utf8_accumulated = 0;
  iree_host_size_t raw_consumed = 0;
  while (utf8_accumulated < token_text.size) {
    uint8_t byte = segment_data[start_position + raw_consumed];
    utf8_accumulated += (byte >= 0x21 && byte <= 0x7E) ? 1 : 2;
    raw_consumed++;
  }
  return raw_consumed;
}

//===----------------------------------------------------------------------===//
// BPE Backtracking: Core Algorithm
//===----------------------------------------------------------------------===//

// Runs the O(n) backtracking BPE encode algorithm on a segment.
// Populates the backtrack_stack with the resulting token sequence.
// The caller emits tokens from the stack after this function returns.
//
// Algorithm: greedy longest-match with pair validation and backtracking.
// For each position, find the longest trie match. If BPE can form the token, it
// can follow the previous token, and its end position is not ruled out, accept.
// Otherwise try shorter prefix tokens. If no prefix works, backtrack to the
// previous token and try its shorter prefixes.
//
// The tokens on the stack are always the BPE encoding of the text before
// |position|. That encoding is unique, so a position that cannot be continued
// once can be ruled out for good.
//
// suffix_data/suffix_length: End-of-word suffix (e.g., "</w>"). BPE runs with
// the suffix attached to the last character, so the last token must be a
// suffixed one.
void iree_tokenizer_bpe_backtrack_encode(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    const uint8_t* segment_data, iree_host_size_t segment_size,
    const char* suffix_data, iree_host_size_t suffix_length) {
  iree_tokenizer_bpe_backtrack_entry_t* stack =
      iree_tokenizer_bpe_state_backtrack_stack(state, model);
  uint64_t* bitfield =
      iree_tokenizer_bpe_state_backtrack_bitfield(state, model);
  iree_tokenizer_bpe_pair_cache_entry_t* pair_cache =
      iree_tokenizer_bpe_state_pair_cache(state, model);

  // Reset only the bitfield words dirtied by the previous segment's
  // backtracking. On the first call, dirty_mask is pre-set to all-ones by
  // state_initialize, so this performs the equivalent of a full init.
  // On subsequent calls with no backtracking, dirty_mask is 0 and this
  // loop body executes zero times.
  uint64_t dirty = state->backtrack.dirty_mask;
  while (dirty) {
    iree_host_size_t word_index =
        (iree_host_size_t)iree_math_count_trailing_zeros_u64(dirty);
    bitfield[word_index] = UINT64_MAX;
    dirty &= dirty - 1;  // Clear lowest set bit.
  }
  state->backtrack.dirty_mask = 0;

  iree_host_size_t stack_count = 0;
  iree_host_size_t position = 0;

  // Tracks the minimum position above which tokens may be popped during
  // backtracking. Byte-fallback tokens are unconditional (they represent the
  // only possible tokenization for that byte) and must never be reverted.
  // When byte-fallback fires at position P, committed_position advances to
  // P+1, preventing any pop from reverting past that point.
  iree_host_size_t committed_position = 0;

  // If the last character has no suffixed token the suffix cannot be applied
  // and the segment is encoded without it.
  const iree_string_view_t suffix =
      iree_make_string_view(suffix_data, suffix_length);
  bool use_suffix = false;
  if (suffix_length > 0) {
    iree_host_size_t last_start = segment_size - 1;
    if (!iree_any_bit_set(model->flags,
                          IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT)) {
      while (last_start > 0 && (segment_data[last_start] & 0xC0) == 0x80) {
        --last_start;
      }
    }
    int32_t suffixed_token = -1;
    iree_host_size_t suffixed_length = 0;
    iree_tokenizer_bpe_trie_longest_match_with_suffix(
        model,
        iree_make_string_view((const char*)segment_data + last_start,
                              segment_size - last_start),
        suffix, &suffixed_token, &suffixed_length);
    use_suffix = suffixed_token >= 0;
  }

  // Get initial longest match.
  int32_t next_token = -1;
  iree_host_size_t next_token_raw_length = 0;
  iree_tokenizer_bpe_backtrack_longest_match(
      model, segment_data, segment_size, &next_token, &next_token_raw_length);

  while (position < segment_size) {
    // If no trie match at this position, fall back to byte-level tokens.
    if (next_token < 0) {
      int32_t byte_token = model->byte_to_token[segment_data[position]];
      if (IREE_UNLIKELY(byte_token < 0)) {
        byte_token = iree_tokenizer_bpe_handle_unknown_byte(
            model, segment_data[position],
            stack_count > 0 ? stack[stack_count - 1].token_id : -1);
      }
      if (byte_token < 0) {
        // FUSE_UNK: byte fused with previous UNK on stack. Skip to next byte.
        // Advance committed_position: the fused byte is definitively handled
        // and must not be re-visited by backtracking. Without this, the
        // backtracking loop can pop past fused positions and re-accept the
        // same token sequence indefinitely (infinite loop).
        position++;
        committed_position = position;
        if (position < segment_size) {
          iree_tokenizer_bpe_backtrack_longest_match(
              model, segment_data + position, segment_size - position,
              &next_token, &next_token_raw_length);
        }
        continue;
      }
      IREE_ASSERT(stack_count < model->backtrack_stack_capacity);
      stack[stack_count].token_id = byte_token;
      stack[stack_count].start_byte = (uint32_t)position;
      stack_count++;
      position++;
      committed_position = position;
      if (position < segment_size) {
        iree_tokenizer_bpe_backtrack_longest_match(
            model, segment_data + position, segment_size - position,
            &next_token, &next_token_raw_length);
      }
      continue;
    }

    int32_t token = next_token;
    iree_host_size_t token_raw_length = next_token_raw_length;
    const int32_t last_token =
        stack_count > 0 ? stack[stack_count - 1].token_id : -1;

    // Check if the rest of the segment is a single suffixed token.
    if (use_suffix) {
      int32_t suffixed_token = -1;
      iree_host_size_t suffixed_length = 0;
      iree_tokenizer_bpe_trie_longest_match_with_suffix(
          model,
          iree_make_string_view((const char*)segment_data + position,
                                segment_size - position),
          suffix, &suffixed_token, &suffixed_length);
      if (suffixed_token >= 0 &&
          iree_tokenizer_bpe_is_first_token_reachable(
              model, (uint32_t)suffixed_token) &&
          (last_token < 0 || iree_tokenizer_bpe_is_valid_token_pair(
                                 model, pair_cache, (uint32_t)last_token,
                                 (uint32_t)suffixed_token))) {
        IREE_ASSERT(stack_count < model->backtrack_stack_capacity);
        stack[stack_count].token_id = suffixed_token;
        stack[stack_count].start_byte = (uint32_t)position;
        stack_count++;
        break;
      }
    }

    for (;;) {
      iree_host_size_t end_position = position + token_raw_length;

      // Accept a candidate only if its end position was not ruled out by prior
      // backtracking, it does not leave out the suffix, BPE can form it, and it
      // can follow the previous token.
      const bool accept =
          iree_tokenizer_bpe_bitfield_is_set(bitfield, end_position) &&
          !(use_suffix && end_position == segment_size) &&
          iree_tokenizer_bpe_is_first_token_reachable(model, (uint32_t)token) &&
          (last_token < 0 ||
           iree_tokenizer_bpe_is_valid_token_pair(
               model, pair_cache, (uint32_t)last_token, (uint32_t)token));

      if (accept) {
        // Push token onto stack and advance position.
        IREE_ASSERT(stack_count < model->backtrack_stack_capacity);
        stack[stack_count].token_id = token;
        stack[stack_count].start_byte = (uint32_t)position;
        stack_count++;
        position = end_position;

        // Find next longest match from new position.
        if (position < segment_size) {
          iree_tokenizer_bpe_backtrack_longest_match(
              model, segment_data + position, segment_size - position,
              &next_token, &next_token_raw_length);
        } else {
          next_token = -1;
        }
        break;

      } else {
        // Try a shorter prefix token.
        uint32_t prefix =
            model->backtrack_tables.next_prefix_match[(uint32_t)token];
        if (prefix != UINT32_MAX) {
          token = (int32_t)prefix;
          token_raw_length = iree_tokenizer_bpe_token_raw_length(
              model, prefix, segment_data, position);
          continue;
        }

        // No shorter prefix available — backtrack.
        iree_tokenizer_bpe_bitfield_clear(
            bitfield, &state->backtrack.dirty_mask, position);

        if (stack_count == 0 ||
            stack[stack_count - 1].start_byte < committed_position) {
          // Either the stack is empty or the top entry is a committed
          // byte-fallback that must not be reverted. Use byte-level fallback
          // at the current position and advance unconditionally.
          int32_t byte_token = model->byte_to_token[segment_data[position]];
          if (byte_token < 0) {
            byte_token = iree_tokenizer_bpe_handle_unknown_byte(
                model, segment_data[position],
                stack_count > 0 ? stack[stack_count - 1].token_id : -1);
          }
          if (byte_token < 0) {
            // FUSE_UNK: byte fused with previous UNK on stack. Skip to next
            // byte.
            position++;
            committed_position = position;
            if (position < segment_size) {
              iree_tokenizer_bpe_backtrack_longest_match(
                  model, segment_data + position, segment_size - position,
                  &next_token, &next_token_raw_length);
            } else {
              next_token = -1;
            }
            break;
          }
          IREE_ASSERT(stack_count < model->backtrack_stack_capacity);
          stack[stack_count].token_id = byte_token;
          stack[stack_count].start_byte = (uint32_t)position;
          stack_count++;
          position++;
          committed_position = position;
          if (position < segment_size) {
            iree_tokenizer_bpe_backtrack_longest_match(
                model, segment_data + position, segment_size - position,
                &next_token, &next_token_raw_length);
          } else {
            next_token = -1;
          }
          break;
        }

        // Pop the previous token and retry it.
        stack_count--;
        position = stack[stack_count].start_byte;
        next_token = stack[stack_count].token_id;
        next_token_raw_length = iree_tokenizer_bpe_token_raw_length(
            model, (uint32_t)next_token, segment_data, position);
        break;
      }
    }
  }

  state->backtrack.stack_count = stack_count;
  state->backtrack.emit_index = 0;
}
