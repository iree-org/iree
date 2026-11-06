// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/local/collective_round.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "iree/base/internal/math.h"
#include "iree/hal/local/collective_channel.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

struct Completion {
  bool done = false;
  iree_status_code_t code = IREE_STATUS_UNKNOWN;
};

void OnReady(void* user_data, iree_status_t status) {
  auto* completion = static_cast<Completion*>(user_data);
  completion->done = true;
  completion->code = iree_status_code(status);
  iree_status_free(status);
}

iree_hal_collective_op_t MakeOp(iree_hal_collective_kind_t kind,
                                iree_hal_collective_reduction_t reduction,
                                iree_hal_collective_element_type_t type) {
  iree_hal_collective_op_t op;
  op.packed = 0;
  op.kind = kind;
  op.reduction = reduction;
  op.element_type = type;
  return op;
}

template <typename T>
iree_byte_span_t Span(std::vector<T>& values) {
  return iree_make_byte_span(values.data(), values.size() * sizeof(T));
}

class CollectiveRoundTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_hal_local_collective_world_create(
        iree_allocator_system(), &world_));
  }
  void TearDown() override {
    for (iree_hal_channel_t* channel : channels_) {
      iree_hal_channel_release(channel);
    }
    iree_hal_local_collective_world_release(world_);
  }

  void CreateGroup(int32_t count) {
    participants_.resize(count);
    channels_.resize(count);
    for (int32_t rank = 0; rank < count; ++rank) {
      iree_hal_channel_params_t params = {};
      params.group = iree_make_cstring_view("g");
      params.rank = rank;
      params.count = count;
      IREE_ASSERT_OK(iree_hal_local_collective_channel_create(
          world_, params, &participants_[rank], iree_allocator_system(),
          &channels_[rank]));
    }
  }

  // Posts one request per rank in |order|, then runs the round's payload work
  // on its owner and returns once every request completed.
  void Run(iree_hal_collective_op_t op, uint32_t param,
           std::vector<iree_byte_span_t> sends,
           std::vector<iree_byte_span_t> recvs, uint64_t element_count,
           std::vector<Completion>& completions,
           std::vector<int32_t> order = {}) {
    int32_t count = static_cast<int32_t>(channels_.size());
    if (order.empty()) {
      for (int32_t rank = 0; rank < count; ++rank) order.push_back(rank);
    }
    completions.assign(count, Completion());
    std::vector<iree_hal_local_collective_request_t*> requests(count);
    for (int32_t rank : order) {
      IREE_ASSERT_OK(iree_hal_local_collective_post(
          channels_[rank], op, param, sends[rank], recvs[rank], element_count,
          OnReady, &completions[rank], &requests[rank]));
    }
    for (iree_hal_local_collective_request_t* request : requests) {
      if (iree_hal_local_collective_request_is_owner(request)) {
        while (!iree_hal_local_collective_execute(request, 16)) {
        }
      }
    }
    for (int32_t rank = 0; rank < count; ++rank) {
      EXPECT_TRUE(completions[rank].done) << "rank " << rank;
      iree_hal_local_collective_request_release(requests[rank]);
    }
  }

  iree_hal_local_collective_world_t* world_ = nullptr;
  std::vector<int> participants_;
  std::vector<iree_hal_channel_t*> channels_;
};

TEST_F(CollectiveRoundTest, TwoRankAllGatherAndSum) {
  CreateGroup(2);
  std::vector<int32_t> send0 = {1, 2, 3};
  std::vector<int32_t> send1 = {4, 5, 6};
  std::vector<int32_t> gathered0(6, -1);
  std::vector<int32_t> gathered1(6, -1);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_GATHER,
             IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32),
      0, {Span(send0), Span(send1)}, {Span(gathered0), Span(gathered1)}, 3,
      completions);
  EXPECT_EQ(completions[0].code, IREE_STATUS_OK);
  EXPECT_EQ(gathered0, std::vector<int32_t>({1, 2, 3, 4, 5, 6}));
  EXPECT_EQ(gathered1, std::vector<int32_t>({1, 2, 3, 4, 5, 6}));

  std::vector<int32_t> a = {1, 2, 3, 4};
  std::vector<int32_t> b = {10, 20, 30, 40};
  std::vector<int32_t> sum0(4, 0);
  std::vector<int32_t> sum1(4, 0);
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_SUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32),
      0, {Span(a), Span(b)}, {Span(sum0), Span(sum1)}, 4, completions);
  EXPECT_EQ(sum0, std::vector<int32_t>({11, 22, 33, 44}));
  EXPECT_EQ(sum1, sum0);
}

TEST_F(CollectiveRoundTest, AllToAllTransposesSegments) {
  CreateGroup(2);
  std::vector<int32_t> send0 = {1, 2, 3, 4};
  std::vector<int32_t> send1 = {5, 6, 7, 8};
  std::vector<int32_t> recv0(4, 0);
  std::vector<int32_t> recv1(4, 0);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_TO_ALL,
             IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32),
      0, {Span(send0), Span(send1)}, {Span(recv0), Span(recv1)}, 4,
      completions);
  EXPECT_EQ(recv0, std::vector<int32_t>({1, 2, 5, 6}));
  EXPECT_EQ(recv1, std::vector<int32_t>({3, 4, 7, 8}));
}

TEST_F(CollectiveRoundTest, BroadcastWritesOnlyNonRoots) {
  CreateGroup(2);
  std::vector<float> unused = {};
  std::vector<float> root_send = {1.5f, 2.5f, 3.5f};
  std::vector<float> recv0(3, 0.0f);
  std::vector<float> root_recv(3, -7.0f);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_BROADCAST,
             IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_FLOAT_32),
      /*param=*/1, {Span(unused), Span(root_send)},
      {Span(recv0), Span(root_recv)}, 3, completions);
  EXPECT_EQ(recv0, std::vector<float>({1.5f, 2.5f, 3.5f}));
  EXPECT_EQ(root_recv, std::vector<float>(3, -7.0f));
}

TEST_F(CollectiveRoundTest, ReduceMinimumToRoot) {
  CreateGroup(2);
  std::vector<int32_t> send0 = {5, -3};
  std::vector<int32_t> send1 = {2, 7};
  std::vector<int32_t> root_recv(2, 0);
  std::vector<int32_t> other_recv(2, 99);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_MINIMUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32),
      /*param=*/0, {Span(send0), Span(send1)},
      {Span(root_recv), Span(other_recv)}, 2, completions);
  EXPECT_EQ(root_recv, std::vector<int32_t>({2, -3}));
  EXPECT_EQ(other_recv, std::vector<int32_t>({99, 99}));
}

// element_count is the per-rank receive count, as for NCCL.
TEST_F(CollectiveRoundTest, ReduceScatterSum) {
  CreateGroup(2);
  std::vector<uint32_t> send0 = {1, 2, 3, 4};
  std::vector<uint32_t> send1 = {10, 20, 30, 40};
  std::vector<uint32_t> recv0(2, 0);
  std::vector<uint32_t> recv1(2, 0);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_REDUCE_SCATTER,
             IREE_HAL_COLLECTIVE_REDUCTION_SUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_UINT_32),
      0, {Span(send0), Span(send1)}, {Span(recv0), Span(recv1)}, 2,
      completions);
  EXPECT_EQ(recv0, std::vector<uint32_t>({11, 22}));
  EXPECT_EQ(recv1, std::vector<uint32_t>({33, 44}));
}

TEST_F(CollectiveRoundTest, AverageAndNarrowMaximum) {
  CreateGroup(2);
  std::vector<float> a = {1.0f, 3.0f};
  std::vector<float> b = {2.0f, 6.0f};
  std::vector<float> avg0(2, 0.0f);
  std::vector<float> avg1(2, 0.0f);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_AVERAGE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_FLOAT_32),
      0, {Span(a), Span(b)}, {Span(avg0), Span(avg1)}, 2, completions);
  EXPECT_EQ(avg0, std::vector<float>({1.5f, 4.5f}));

  std::vector<uint16_t> x = {iree_math_f32_to_bf16(1.0f),
                             iree_math_f32_to_bf16(-2.0f)};
  std::vector<uint16_t> y = {iree_math_f32_to_bf16(0.5f),
                             iree_math_f32_to_bf16(4.0f)};
  std::vector<uint16_t> max0(2, 0);
  std::vector<uint16_t> max1(2, 0);
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_MAXIMUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_BFLOAT_16),
      0, {Span(x), Span(y)}, {Span(max0), Span(max1)}, 2, completions);
  EXPECT_EQ(iree_math_bf16_to_f32(max0[0]), 1.0f);
  EXPECT_EQ(iree_math_bf16_to_f32(max0[1]), 4.0f);
}

// Each rank reduces into its own send buffer; the peer's inputs are read
// before any output is written.
TEST_F(CollectiveRoundTest, InPlaceAllReduce) {
  CreateGroup(2);
  std::vector<int32_t> buffer0 = {1, 2};
  std::vector<int32_t> buffer1 = {3, 4};
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_SUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32),
      0, {Span(buffer0), Span(buffer1)}, {Span(buffer0), Span(buffer1)}, 2,
      completions);
  EXPECT_EQ(buffer0, std::vector<int32_t>({4, 6}));
  EXPECT_EQ(buffer1, std::vector<int32_t>({4, 6}));
}

TEST_F(CollectiveRoundTest, ZeroCountCompletes) {
  CreateGroup(2);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_SUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32),
      0, {iree_byte_span_empty(), iree_byte_span_empty()},
      {iree_byte_span_empty(), iree_byte_span_empty()}, 0, completions);
  EXPECT_EQ(completions[0].code, IREE_STATUS_OK);
  EXPECT_EQ(completions[1].code, IREE_STATUS_OK);
}

TEST_F(CollectiveRoundTest, MetadataMismatch) {
  CreateGroup(2);
  std::vector<int32_t> send0(4, 1);
  std::vector<int32_t> send1(4, 1);
  std::vector<int32_t> recv0(4, 0);
  std::vector<int32_t> recv1(4, 0);
  iree_hal_collective_op_t op = MakeOp(
      IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE, IREE_HAL_COLLECTIVE_REDUCTION_SUM,
      IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  std::array<Completion, 2> completions;
  std::array<iree_hal_local_collective_request_t*, 2> requests = {};
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], op, 0, Span(send0), Span(recv0), 4, OnReady,
      &completions[0], &requests[0]));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], op, 0, Span(send1), Span(recv1), 3, OnReady,
      &completions[1], &requests[1]));
  ASSERT_TRUE(iree_hal_local_collective_request_is_owner(requests[1]));
  while (!iree_hal_local_collective_execute(requests[1], 16)) {
  }
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(completions[i].done);
    EXPECT_EQ(completions[i].code, IREE_STATUS_INVALID_ARGUMENT);
    iree_hal_local_collective_request_release(requests[i]);
  }
  EXPECT_EQ(recv0, std::vector<int32_t>(4, 0));
}

// Rank 1 posts both of its rounds before rank 0 posts any: rounds pair by
// per-endpoint ordinal, not by arrival.
TEST_F(CollectiveRoundTest, RoundsMatchByOrdinal) {
  CreateGroup(2);
  iree_hal_collective_op_t op = MakeOp(
      IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE, IREE_HAL_COLLECTIVE_REDUCTION_SUM,
      IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  std::vector<int32_t> first0 = {1}, first1 = {2};
  std::vector<int32_t> second0 = {100}, second1 = {200};
  std::vector<int32_t> out_first0(1), out_first1(1);
  std::vector<int32_t> out_second0(1), out_second1(1);
  std::array<Completion, 4> completions;
  std::array<iree_hal_local_collective_request_t*, 4> requests = {};
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], op, 0, Span(first1), Span(out_first1), 1, OnReady,
      &completions[0], &requests[0]));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], op, 0, Span(second1), Span(out_second1), 1, OnReady,
      &completions[1], &requests[1]));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], op, 0, Span(first0), Span(out_first0), 1, OnReady,
      &completions[2], &requests[2]));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], op, 0, Span(second0), Span(out_second0), 1, OnReady,
      &completions[3], &requests[3]));
  for (auto* request : requests) {
    if (iree_hal_local_collective_request_is_owner(request)) {
      while (!iree_hal_local_collective_execute(request, 16)) {
      }
    }
  }
  for (int i = 0; i < 4; ++i) {
    EXPECT_TRUE(completions[i].done);
    iree_hal_local_collective_request_release(requests[i]);
  }
  EXPECT_EQ(out_first0[0], 3);
  EXPECT_EQ(out_first1[0], 3);
  EXPECT_EQ(out_second0[0], 300);
  EXPECT_EQ(out_second1[0], 300);
}

// Drives every owned piece of payload work of |request| to completion.
void Drain(iree_hal_local_collective_request_t* request) {
  while (iree_hal_local_collective_request_is_owner(request) &&
         !iree_hal_local_collective_execute(request, 16)) {
  }
}

uint32_t SendRecvParam(int16_t target, int16_t source) {
  return (uint32_t)(uint16_t)target | ((uint32_t)(uint16_t)source << 16);
}

TEST_F(CollectiveRoundTest, SendRecvAndInPlace) {
  CreateGroup(2);
  iree_hal_collective_op_t send_op =
      MakeOp(IREE_HAL_COLLECTIVE_KIND_SEND, IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  iree_hal_collective_op_t recv_op =
      MakeOp(IREE_HAL_COLLECTIVE_KIND_RECV, IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  iree_hal_collective_op_t send_recv_op = MakeOp(
      IREE_HAL_COLLECTIVE_KIND_SEND_RECV, IREE_HAL_COLLECTIVE_REDUCTION_NONE,
      IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);

  // Rank 0 sends before rank 1 receives; rank 0 then reuses its buffer, which
  // must not change what rank 1 receives.
  std::vector<int32_t> payload = {7, 8, 9};
  // Sentinels around a nonzero-offset receive span.
  std::vector<int32_t> landing = {-1, 0, 0, 0, -2};
  std::array<Completion, 2> completions;
  iree_hal_local_collective_request_t* send = nullptr;
  iree_hal_local_collective_request_t* recv = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], send_op, /*target=*/1, Span(payload),
      iree_byte_span_empty(), 3, OnReady, &completions[0], &send));
  Drain(send);
  EXPECT_TRUE(completions[0].done);
  payload.assign({70, 80, 90});
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], recv_op, /*source=*/0, iree_byte_span_empty(),
      iree_make_byte_span(landing.data() + 1, 3 * sizeof(int32_t)), 3, OnReady,
      &completions[1], &recv));
  Drain(recv);
  EXPECT_TRUE(completions[1].done);
  EXPECT_EQ(completions[1].code, IREE_STATUS_OK);
  EXPECT_EQ(landing, std::vector<int32_t>({-1, 7, 8, 9, -2}));
  iree_hal_local_collective_request_release(send);
  iree_hal_local_collective_request_release(recv);

  // Rank 0 receives before rank 1 sends: the sender delivers.
  std::vector<int32_t> reply = {5, 6, 0};
  std::vector<int32_t> reply_landing(3, 0);
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], recv_op, /*source=*/1, iree_byte_span_empty(),
      Span(reply_landing), 3, OnReady, &completions[0], &recv));
  EXPECT_FALSE(iree_hal_local_collective_request_is_owner(recv));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], send_op, /*target=*/0, Span(reply), iree_byte_span_empty(),
      3, OnReady, &completions[1], &send));
  Drain(send);
  EXPECT_EQ(reply_landing, std::vector<int32_t>({5, 6, 0}));
  iree_hal_local_collective_request_release(send);
  iree_hal_local_collective_request_release(recv);

  // Both ranks exchange with SEND_RECV; both post before either runs.
  std::vector<int32_t> mine0 = {1, 2, 3};
  std::vector<int32_t> mine1 = {4, 5, 6};
  std::vector<int32_t> got0(3, 0);
  std::vector<int32_t> got1(3, 0);
  iree_hal_local_collective_request_t* exchange0 = nullptr;
  iree_hal_local_collective_request_t* exchange1 = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], send_recv_op, SendRecvParam(1, 1), Span(mine0), Span(got0),
      3, OnReady, &completions[0], &exchange0));
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], send_recv_op, SendRecvParam(0, 0), Span(mine1), Span(got1),
      3, OnReady, &completions[1], &exchange1));
  Drain(exchange0);
  Drain(exchange1);
  EXPECT_TRUE(completions[0].done);
  EXPECT_TRUE(completions[1].done);
  EXPECT_EQ(got0, std::vector<int32_t>({4, 5, 6}));
  EXPECT_EQ(got1, std::vector<int32_t>({1, 2, 3}));
  iree_hal_local_collective_request_release(exchange0);
  iree_hal_local_collective_request_release(exchange1);

  // A source of -1 zero-fills the receive span.
  std::vector<int32_t> nothing_in = {-1, 11, 12, 13, -2};
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], send_recv_op, SendRecvParam(-1, -1), iree_byte_span_empty(),
      iree_make_byte_span(nothing_in.data() + 1, 3 * sizeof(int32_t)), 3,
      OnReady, &completions[0], &exchange0));
  Drain(exchange0);
  EXPECT_TRUE(completions[0].done);
  EXPECT_EQ(nothing_in, std::vector<int32_t>({-1, 0, 0, 0, -2}));
  iree_hal_local_collective_request_release(exchange0);
}

// Narrow integer averages divide by the group size in 64 bits: 100 / 200 and
// 100 / 256 both truncate to 0.
TEST_F(CollectiveRoundTest, NarrowAverageOverLargeGroups) {
  for (int32_t count : {200, 256}) {
    for (iree_hal_channel_t* channel : channels_) {
      iree_hal_channel_release(channel);
    }
    channels_.clear();
    CreateGroup(count);
    std::vector<std::vector<uint8_t>> sends(count, std::vector<uint8_t>(1, 0));
    std::vector<std::vector<uint8_t>> recvs(count, std::vector<uint8_t>(1, 77));
    sends[0][0] = 100;
    std::vector<iree_byte_span_t> send_spans;
    std::vector<iree_byte_span_t> recv_spans;
    for (int32_t rank = 0; rank < count; ++rank) {
      send_spans.push_back(Span(sends[rank]));
      recv_spans.push_back(Span(recvs[rank]));
    }
    std::vector<Completion> completions;
    Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
               IREE_HAL_COLLECTIVE_REDUCTION_AVERAGE,
               count == 200 ? IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_8
                            : IREE_HAL_COLLECTIVE_ELEMENT_TYPE_UINT_8),
        0, send_spans, recv_spans, 1, completions);
    EXPECT_EQ(recvs[0][0], 0) << "group of " << count;
  }
}

// A NaN on any rank propagates through MINIMUM and MAXIMUM.
TEST_F(CollectiveRoundTest, NanPropagatesFromAnyRank) {
  CreateGroup(2);
  float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> a = {nan, 1.0f};
  std::vector<float> b = {1.0f, nan};
  std::vector<float> out0(2, 0.0f);
  std::vector<float> out1(2, 0.0f);
  std::vector<Completion> completions;
  Run(MakeOp(IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE,
             IREE_HAL_COLLECTIVE_REDUCTION_MAXIMUM,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_FLOAT_32),
      0, {Span(a), Span(b)}, {Span(out0), Span(out1)}, 2, completions);
  EXPECT_TRUE(std::isnan(out0[0]));
  EXPECT_TRUE(std::isnan(out0[1]));
}

// Execute after the round retired is a no-op that reports completion.
TEST_F(CollectiveRoundTest, ExecuteAfterRetireIsIdempotent) {
  CreateGroup(2);
  std::vector<int32_t> a = {1};
  std::vector<int32_t> b = {2};
  std::vector<int32_t> out0(1), out1(1);
  std::array<Completion, 2> completions;
  std::array<iree_hal_local_collective_request_t*, 2> requests = {};
  iree_hal_collective_op_t op = MakeOp(
      IREE_HAL_COLLECTIVE_KIND_ALL_REDUCE, IREE_HAL_COLLECTIVE_REDUCTION_SUM,
      IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  IREE_ASSERT_OK(iree_hal_local_collective_post(channels_[0], op, 0, Span(a),
                                                Span(out0), 1, OnReady,
                                                &completions[0], &requests[0]));
  IREE_ASSERT_OK(iree_hal_local_collective_post(channels_[1], op, 0, Span(b),
                                                Span(out1), 1, OnReady,
                                                &completions[1], &requests[1]));
  EXPECT_TRUE(iree_hal_local_collective_execute(requests[1], 1 << 20));
  EXPECT_TRUE(iree_hal_local_collective_execute(requests[1], 1 << 20));
  EXPECT_FALSE(iree_hal_local_collective_request_is_owner(requests[1]));
  EXPECT_EQ(out0[0], 3);
  for (auto* request : requests) {
    iree_hal_local_collective_request_release(request);
  }
}

// A group reopened after all handles closed is a new group: a send nobody
// received in the old one does not reach the new receiver.
TEST_F(CollectiveRoundTest, ReopenedGroupDropsStaleMessages) {
  CreateGroup(2);
  iree_hal_collective_op_t send_op =
      MakeOp(IREE_HAL_COLLECTIVE_KIND_SEND, IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  iree_hal_collective_op_t recv_op =
      MakeOp(IREE_HAL_COLLECTIVE_KIND_RECV, IREE_HAL_COLLECTIVE_REDUCTION_NONE,
             IREE_HAL_COLLECTIVE_ELEMENT_TYPE_SINT_32);
  std::vector<int32_t> stale = {111};
  Completion completion;
  iree_hal_local_collective_request_t* request = nullptr;
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], send_op, 1, Span(stale), iree_byte_span_empty(), 1, OnReady,
      &completion, &request));
  Drain(request);
  iree_hal_local_collective_request_release(request);
  uint64_t old_id = iree_hal_local_collective_channel_group_id(channels_[0]);
  for (iree_hal_channel_t* channel : channels_) {
    iree_hal_channel_release(channel);
  }
  channels_.clear();
  CreateGroup(2);
  EXPECT_NE(iree_hal_local_collective_channel_group_id(channels_[0]), old_id);
  std::vector<int32_t> fresh = {222};
  std::vector<int32_t> landing = {0};
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[0], send_op, 1, Span(fresh), iree_byte_span_empty(), 1, OnReady,
      &completion, &request));
  Drain(request);
  iree_hal_local_collective_request_release(request);
  IREE_ASSERT_OK(iree_hal_local_collective_post(
      channels_[1], recv_op, 0, iree_byte_span_empty(), Span(landing), 1,
      OnReady, &completion, &request));
  Drain(request);
  iree_hal_local_collective_request_release(request);
  EXPECT_EQ(landing[0], 222);
}

}  // namespace
