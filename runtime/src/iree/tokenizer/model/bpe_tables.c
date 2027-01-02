// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// BPE table construction: builds split_table, effective_rank, and
// token_reachable bitmap used by the backtracking algorithm.

#include "iree/base/api.h"
#include "iree/base/internal/math.h"
#include "iree/tokenizer/model/bpe_internal.h"
#include "iree/tokenizer/vocab/vocab_merge_hash.h"
#include "iree/tokenizer/vocab/vocab_trie.h"

//===----------------------------------------------------------------------===//
// BPE Backtracking: Pair Validation
//===----------------------------------------------------------------------===//

// BPE is deterministic, so a token that BPE can form has exactly one merge
// history. The history of a pair is the two token histories interleaved, for
// as long as nothing merges across the boundary. This walks that interleaving
// backward from |left| and |right|. At each step it checks whether the two
// tokens touching the boundary would have merged before the next merge of the
// history. Because the interleaving does not depend on the tokens around the
// pair, a sequence of reachable tokens is the BPE encoding of its text exactly
// when every adjacent pair passes.
//
// Merges are undone in decreasing formation_rank. Equal ranks are the same
// merge at two positions, and BPE applies the leftmost one first, so |right| is
// undone first.
bool iree_tokenizer_bpe_is_boundary_stable(
    const iree_tokenizer_bpe_model_t* model, uint32_t left, uint32_t right,
    uint32_t limit) {
  const iree_tokenizer_bpe_split_entry_t* split_table =
      model->backtrack_tables.split_table;
  const uint32_t* effective_rank = model->backtrack_tables.effective_rank;
  const uint32_t* formation_rank = model->backtrack_tables.formation_rank;
  while (true) {
    // The rank must come from this merge and not from the token it produces:
    // several merges can produce the same token.
    iree_tokenizer_merge_hash_result_t merge =
        iree_tokenizer_vocab_merge_hash_lookup(model->merge_hash, (int32_t)left,
                                               (int32_t)right);
    if (iree_tokenizer_merge_hash_result_is_valid(merge) &&
        merge.rank + 1 < limit) {
      return false;
    }

    const bool left_is_base = split_table[left].left_id == left;
    const bool right_is_base = split_table[right].left_id == right;
    if (left_is_base && right_is_base) return true;

    // The limit is the highest rank BPE reaches while the tokens now touching
    // the boundary wait to be merged. That is the rank of the undone merge,
    // unless that merge was itself waiting for a higher ranked one.
    if (!left_is_base &&
        (right_is_base || formation_rank[left] > formation_rank[right])) {
      const uint32_t inner = split_table[left].right_id;
      limit = formation_rank[inner] < formation_rank[left]
                  ? formation_rank[left]
                  : effective_rank[left];
      left = inner;
    } else {
      const uint32_t inner = split_table[right].left_id;
      const uint32_t outer = split_table[right].right_id;
      // A merge across the boundary is left of the undone merge and wins ties.
      limit = (formation_rank[inner] < formation_rank[right] ||
                       formation_rank[outer] == formation_rank[right]
                   ? formation_rank[right]
                   : effective_rank[right]) +
              1;
      right = inner;
    }
  }
}

bool iree_tokenizer_bpe_is_first_token_reachable(
    const iree_tokenizer_bpe_model_t* model, uint32_t token) {
  return iree_any_bit_set(model->backtrack_tables.token_reachable[token / 64],
                          1ull << (token % 64));
}

static void iree_tokenizer_bpe_set_token_reachable(
    iree_tokenizer_bpe_model_t* model, uint32_t token) {
  model->backtrack_tables.token_reachable[token / 64] |= 1ull << (token % 64);
}

//===----------------------------------------------------------------------===//
// BPE Backtracking: Table Construction
//===----------------------------------------------------------------------===//

// Returns the number of UTF-8 codepoints in |text|.
static iree_host_size_t iree_tokenizer_bpe_codepoint_count(
    iree_string_view_t text) {
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < text.size; ++i) {
    if (((uint8_t)text.data[i] & 0xC0) != 0x80) ++count;
  }
  return count;
}

void iree_tokenizer_bpe_compute_reachability(
    iree_tokenizer_bpe_model_t* model) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_vocab_t* vocab = model->vocab;
  const iree_tokenizer_bpe_backtrack_tables_t* tables =
      &model->backtrack_tables;
  const iree_string_view_t suffix = iree_make_string_view(
      model->end_of_word_suffix, model->end_of_word_suffix_length);
  memset(tables->token_reachable, 0,
         iree_host_size_ceil_div(model->vocab_capacity, 64) * sizeof(uint64_t));

  // BPE starts from single codepoints. The last one carries the suffix.
  for (iree_host_size_t i = 0; i < model->vocab_capacity; ++i) {
    tables->split_table[i].left_id = (uint32_t)i;
    tables->split_table[i].right_id = (uint32_t)i;
    tables->formation_rank[i] = 0;
    iree_string_view_t text =
        iree_tokenizer_vocab_token_text(vocab, (int32_t)i);
    if (suffix.size > 0 && text.size > suffix.size) {
      iree_string_view_consume_suffix(&text, suffix);
    }
    if (iree_tokenizer_bpe_codepoint_count(text) <= 1) {
      iree_tokenizer_bpe_set_token_reachable(model, (uint32_t)i);
    }
  }

  // Find the merge that forms each remaining token. A merge qualifies if both
  // inputs are reachable and nothing merges across their boundary first. At
  // most one merge per token does. Merges can be listed before the merges they
  // need, so repeat until nothing changes.
  const iree_host_size_t merge_count = iree_tokenizer_vocab_merge_count(vocab);
  bool changed = true;
  while (changed) {
    changed = false;
    for (iree_host_size_t rank = 0; rank < merge_count; ++rank) {
      const iree_tokenizer_merge_t merge =
          iree_tokenizer_vocab_merge(vocab, rank);
      const uint32_t left = (uint32_t)merge.left_id;
      const uint32_t right = (uint32_t)merge.right_id;
      const iree_tokenizer_merge_hash_result_t result =
          iree_tokenizer_vocab_merge_hash_lookup(model->merge_hash,
                                                 merge.left_id, merge.right_id);
      if (!iree_tokenizer_merge_hash_result_is_valid(result) ||
          (iree_host_size_t)result.result_id >= model->vocab_capacity) {
        continue;
      }
      const uint32_t token = (uint32_t)result.result_id;
      if (iree_tokenizer_bpe_is_first_token_reachable(model, token) ||
          !iree_tokenizer_bpe_is_first_token_reachable(model, left) ||
          !iree_tokenizer_bpe_is_first_token_reachable(model, right)) {
        continue;
      }
      const uint32_t effective_rank = result.rank + 1;
      if (!iree_tokenizer_bpe_is_boundary_stable(model, left, right,
                                                 effective_rank)) {
        continue;
      }
      tables->split_table[token].left_id = left;
      tables->split_table[token].right_id = right;
      tables->effective_rank[token] = effective_rank;
      tables->formation_rank[token] =
          iree_max(effective_rank, iree_max(tables->formation_rank[left],
                                            tables->formation_rank[right]));
      iree_tokenizer_bpe_set_token_reachable(model, token);
      changed = true;
    }
  }

  // Longer tokens that are matchable but that no merge produces are accepted as
  // is. This is done last because BPE cannot build other tokens from them. They
  // have an effective rank of 1, like the result of the first merge.
  int32_t first_merge_result = -1;
  if (merge_count > 0) {
    const iree_tokenizer_merge_t merge = iree_tokenizer_vocab_merge(vocab, 0);
    first_merge_result = iree_tokenizer_vocab_merge_hash_lookup(
                             model->merge_hash, merge.left_id, merge.right_id)
                             .result_id;
  }
  for (iree_host_size_t i = 0; i < model->vocab_capacity; ++i) {
    if (tables->effective_rank[i] == 1 && (int32_t)i != first_merge_result) {
      iree_tokenizer_bpe_set_token_reachable(model, (uint32_t)i);
    }
  }
  IREE_TRACE_ZONE_END(z0);
}

// Allocates the backtracking tables and fills them in.
//
// effective_rank is 0 for tokens that take no part in merges (added tokens,
// unused) and 1 + the merge rank for merged tokens. Multi-byte tokens that are
// merge inputs but never merge results get 1 to mark them as matchable by the
// backtracking algorithm.
iree_status_t iree_tokenizer_bpe_build_backtrack_tables(
    iree_tokenizer_bpe_model_t* model) {
  IREE_TRACE_ZONE_BEGIN(z0);

  const iree_tokenizer_vocab_t* vocab = model->vocab;
  iree_host_size_t vocab_capacity = model->vocab_capacity;
  iree_host_size_t merge_count = iree_tokenizer_vocab_merge_count(vocab);

  // Allocate all backtrack tables in a single slab.
  iree_host_size_t reachable_words = (vocab_capacity + 63) / 64;
  iree_host_size_t slab_size = 0;
  iree_host_size_t split_table_offset = 0;
  iree_host_size_t next_prefix_offset = 0;
  iree_host_size_t effective_rank_offset = 0;
  iree_host_size_t formation_rank_offset = 0;
  iree_host_size_t token_reachable_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          /*base_size=*/0, &slab_size,
          IREE_STRUCT_FIELD(vocab_capacity, iree_tokenizer_bpe_split_entry_t,
                            &split_table_offset),
          IREE_STRUCT_FIELD(vocab_capacity, uint32_t, &next_prefix_offset),
          IREE_STRUCT_FIELD(vocab_capacity, uint32_t, &effective_rank_offset),
          IREE_STRUCT_FIELD(vocab_capacity, uint32_t, &formation_rank_offset),
          IREE_STRUCT_FIELD_ALIGNED(reachable_words, uint64_t,
                                    iree_alignof(uint64_t),
                                    &token_reachable_offset)));

  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(model->allocator, slab_size,
                                &model->backtrack_tables.slab));

  uint8_t* slab = (uint8_t*)model->backtrack_tables.slab;
  model->backtrack_tables.split_table =
      (iree_tokenizer_bpe_split_entry_t*)(slab + split_table_offset);
  model->backtrack_tables.next_prefix_match =
      (uint32_t*)(slab + next_prefix_offset);
  model->backtrack_tables.effective_rank =
      (uint32_t*)(slab + effective_rank_offset);
  model->backtrack_tables.formation_rank =
      (uint32_t*)(slab + formation_rank_offset);
  model->backtrack_tables.token_reachable =
      (uint64_t*)(slab + token_reachable_offset);

  // Initialize: base tokens map to (self, self), rank 0, no prefix.
  for (iree_host_size_t i = 0; i < vocab_capacity; ++i) {
    model->backtrack_tables.split_table[i].left_id = (uint32_t)i;
    model->backtrack_tables.split_table[i].right_id = (uint32_t)i;
    model->backtrack_tables.effective_rank[i] = 0;
    model->backtrack_tables.formation_rank[i] = 0;
    model->backtrack_tables.next_prefix_match[i] = UINT32_MAX;
  }

  // Mark merge results as matchable. compute_reachability replaces the rank
  // with that of the merge that actually forms the token.
  for (iree_host_size_t rank = 0; rank < merge_count; ++rank) {
    iree_tokenizer_merge_t merge = iree_tokenizer_vocab_merge(vocab, rank);

    // Get result_id directly from merge_hash instead of concatenating strings.
    iree_tokenizer_merge_hash_result_t merge_result =
        iree_tokenizer_vocab_merge_hash_lookup(model->merge_hash, merge.left_id,
                                               merge.right_id);
    int32_t result_id = merge_result.result_id;
    if (result_id < 0 || (iree_host_size_t)result_id >= vocab_capacity) {
      continue;
    }

    // The trie may store a different token_id for the same text when duplicate
    // tokens exist (the vocab hash returns the first ID, the trie the last).
    // We must set effective_rank on both so that is_boundary_stable (which
    // uses the merge_hash's result_id) and backtrack_longest_match (which uses
    // the trie's token_id) both see the correct rank.
    //
    // Walk the trie with the result token's text (already stored in vocab)
    // instead of concatenating left+right into a temporary buffer.
    int32_t trie_result_id = -1;
    {
      iree_string_view_t result_text =
          iree_tokenizer_vocab_token_text(vocab, result_id);
      iree_tokenizer_trie_cursor_t trie_cursor;
      iree_tokenizer_trie_cursor_reset(&trie_cursor, model->trie);
      bool trie_walk_ok = true;
      for (iree_host_size_t ci = 0; ci < result_text.size; ++ci) {
        if (!iree_tokenizer_trie_cursor_advance(
                &trie_cursor, (uint8_t)result_text.data[ci])) {
          trie_walk_ok = false;
          break;
        }
      }
      if (trie_walk_ok) {
        trie_result_id = iree_tokenizer_trie_cursor_token_id(&trie_cursor);
      }
    }

    // First merge producing this result wins (set on vocab_lookup ID).
    if (model->backtrack_tables.effective_rank[result_id] == 0) {
      model->backtrack_tables.effective_rank[result_id] = (uint32_t)(rank + 1);
    }

    // Also set on trie ID if it differs (handles duplicate tokens).
    if (trie_result_id >= 0 &&
        (iree_host_size_t)trie_result_id < vocab_capacity &&
        trie_result_id != result_id &&
        model->backtrack_tables.effective_rank[trie_result_id] == 0) {
      model->backtrack_tables.effective_rank[trie_result_id] =
          (uint32_t)(rank + 1);
    }
  }

  // Mark multi-byte merge participants as matchable.
  //
  // Some base vocabulary tokens (e.g., SentencePiece's ▁ character, U+2581)
  // span multiple bytes but are never produced by a merge — they are
  // pre-defined in the vocabulary. However, they DO participate as left/right
  // components in other merges (e.g., "▁" + "Hello" → "▁Hello").
  //
  // The backtracking longest_match only accepts multi-byte trie matches when
  // effective_rank > 0. Without this pass, these base tokens would be rejected
  // by the trie and decomposed into byte-fallback tokens, which is incorrect.
  //
  // Setting effective_rank = 1 is safe for is_boundary_stable because that
  // function detects base tokens via the split_table self-reference check
  // (split_table[id] == {id, id}), not via effective_rank.
  for (iree_host_size_t rank = 0; rank < merge_count; ++rank) {
    iree_tokenizer_merge_t merge = iree_tokenizer_vocab_merge(vocab, rank);
    if ((iree_host_size_t)merge.left_id < vocab_capacity &&
        model->backtrack_tables.effective_rank[(uint32_t)merge.left_id] == 0) {
      iree_string_view_t text =
          iree_tokenizer_vocab_token_text(vocab, merge.left_id);
      if (text.size > 1) {
        model->backtrack_tables.effective_rank[(uint32_t)merge.left_id] = 1;
      }
    }
    if ((iree_host_size_t)merge.right_id < vocab_capacity &&
        model->backtrack_tables.effective_rank[(uint32_t)merge.right_id] == 0) {
      iree_string_view_t text =
          iree_tokenizer_vocab_token_text(vocab, merge.right_id);
      if (text.size > 1) {
        model->backtrack_tables.effective_rank[(uint32_t)merge.right_id] = 1;
      }
    }
  }

  // Mark multi-byte vocabulary tokens as matchable when their bytes cannot be
  // tokenized via byte_to_token (i.e., no single-byte tokens exist for them).
  //
  // Tokens like CJK characters ("你", "好", etc.) exist in vocabularies like
  // TinyLlama as single tokens but never participate in any merge. Their UTF-8
  // bytes (e.g., 0xE4, 0xBD, 0xA0 for "你") don't have single-byte tokens in
  // the vocabulary. Without this pass, they would have effective_rank == 0 and
  // be rejected by the trie match, falling back to byte-level tokens (<0xNN>)
  // instead of matching directly.
  //
  // Tokens whose bytes DO have single-byte tokens (e.g., "aa" where both bytes
  // have token "a") are NOT marked. These tokens require a merge rule to be
  // produced; otherwise, their bytes are tokenized individually.
  //
  // We exclude tokens with the SPECIAL attribute (BOS, EOS, etc.) since those
  // are typically added tokens that should not be matched during normal
  // tokenization.
  for (iree_host_size_t token_id = 0; token_id < vocab_capacity; ++token_id) {
    if (model->backtrack_tables.effective_rank[token_id] > 0) {
      continue;  // Already marked.
    }
    iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(vocab, (int32_t)token_id);
    if (attrs & IREE_TOKENIZER_TOKEN_ATTR_SPECIAL) continue;  // Skip special.
    iree_string_view_t text =
        iree_tokenizer_vocab_token_text(vocab, (int32_t)token_id);
    if (text.size <= 1) continue;  // Single-byte tokens always matchable.

    // Check if any byte of this token lacks a single-byte token.
    // If so, this token must be directly matchable (no BPE decomposition).
    bool has_unmatchable_byte = false;
    for (iree_host_size_t i = 0; i < text.size; ++i) {
      uint8_t byte = (uint8_t)text.data[i];
      if (model->byte_to_token[byte] < 0) {
        has_unmatchable_byte = true;
        break;
      }
    }
    if (has_unmatchable_byte) {
      model->backtrack_tables.effective_rank[token_id] = 1;
    }
  }

  // Build next_prefix_match: for each token, walk the trie to find the longest
  // proper prefix that is itself a valid token.
  for (iree_host_size_t token_id = 0; token_id < vocab_capacity; ++token_id) {
    iree_string_view_t text =
        iree_tokenizer_vocab_token_text(vocab, (int32_t)token_id);
    if (text.size <= 1) continue;  // Single-byte tokens have no proper prefix.

    iree_tokenizer_trie_cursor_t cursor;
    iree_tokenizer_trie_cursor_reset(&cursor, model->trie);

    int32_t last_prefix_id = -1;
    for (iree_host_size_t byte_index = 0; byte_index < text.size;
         ++byte_index) {
      if (!iree_tokenizer_trie_cursor_advance(&cursor,
                                              (uint8_t)text.data[byte_index])) {
        break;
      }
      // Any token found before the last byte is a proper prefix.
      if (byte_index < text.size - 1) {
        int32_t prefix_id = iree_tokenizer_trie_cursor_token_id(&cursor);
        if (prefix_id >= 0) {
          last_prefix_id = prefix_id;
        }
      }
    }

    if (last_prefix_id >= 0) {
      model->backtrack_tables.next_prefix_match[token_id] =
          (uint32_t)last_prefix_id;
    }
  }

  iree_tokenizer_bpe_compute_reachability(model);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}
