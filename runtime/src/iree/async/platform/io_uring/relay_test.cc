// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/async/relay.h"

#include <vector>

#include "iree/async/notification.h"
#include "iree/async/platform/io_uring/api.h"
#include "iree/async/proactor.h"
#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// One persistent notification-to-notification relay.
struct RelayChannel {
  iree_async_notification_t* source = nullptr;
  iree_async_notification_t* sink = nullptr;
  iree_async_relay_t* relay = nullptr;
};

// Polls until every sink epoch differs from |observed_epochs| or the budget
// runs out. Returns the number of sinks that advanced.
static size_t PollUntilSinksAdvance(
    iree_async_proactor_t* proactor, const std::vector<RelayChannel>& channels,
    const std::vector<uint32_t>& observed_epochs) {
  const iree_time_t deadline_ns = iree_time_now() + iree_make_duration_ms(5000);
  size_t advanced_count = 0;
  do {
    iree_status_ignore(
        iree_async_proactor_poll(proactor, iree_make_timeout_ms(10), nullptr));
    advanced_count = 0;
    for (size_t i = 0; i < channels.size(); ++i) {
      if (iree_async_notification_query_epoch(channels[i].sink) !=
          observed_epochs[i]) {
        ++advanced_count;
      }
    }
  } while (advanced_count < channels.size() && iree_time_now() < deadline_ns);
  return advanced_count;
}

// The kernel ends a multishot POLL_ADD when it cannot post a CQE because the
// completion queue is full. Persistent relays must keep forwarding after such
// a burst, and their handles must stay valid until unregister_relay.
TEST(IoUringRelayTest, PersistentRelaysSurviveCompletionQueueOverflow) {
  // A small ring so that one burst of signals overflows the completion queue.
  static const iree_host_size_t kRingEntries = 8;
  static const size_t kChannelCount = 64;
  static const int kRoundCount = 3;

  iree_async_proactor_options_t options = iree_async_proactor_options_default();
  options.max_concurrent_operations = kRingEntries;
  iree_async_proactor_t* proactor = nullptr;
  iree_status_t status = iree_async_proactor_create_io_uring(
      options, iree_allocator_system(), &proactor);
  if (iree_status_is_unavailable(status)) {
    iree_status_ignore(status);
    GTEST_SKIP() << "io_uring not available on this system";
  }
  IREE_ASSERT_OK(status);

  // The first poll enables the ring, so that each registration below reaches
  // the kernel right away instead of filling the small submission queue.
  iree_status_ignore(
      iree_async_proactor_poll(proactor, iree_immediate_timeout(), nullptr));

  std::vector<RelayChannel> channels(kChannelCount);
  for (auto& channel : channels) {
    IREE_ASSERT_OK(iree_async_notification_create(
        proactor, IREE_ASYNC_NOTIFICATION_FLAG_NONE, &channel.source));
    IREE_ASSERT_OK(iree_async_notification_create(
        proactor, IREE_ASYNC_NOTIFICATION_FLAG_NONE, &channel.sink));
    IREE_ASSERT_OK(iree_async_proactor_register_relay(
        proactor, iree_async_relay_source_from_notification(channel.source),
        iree_async_relay_sink_signal_notification(channel.sink, INT32_MAX),
        IREE_ASYNC_RELAY_FLAG_PERSISTENT,
        iree_async_relay_error_callback_none(), &channel.relay));
  }

  std::vector<uint32_t> observed_epochs(kChannelCount);
  for (int round = 0; round < kRoundCount; ++round) {
    for (size_t i = 0; i < kChannelCount; ++i) {
      observed_epochs[i] =
          iree_async_notification_query_epoch(channels[i].sink);
    }
    // Signal every source before polling: more completions than the
    // completion queue holds.
    for (auto& channel : channels) {
      iree_async_notification_signal(channel.source, 1);
    }
    EXPECT_EQ(PollUntilSinksAdvance(proactor, channels, observed_epochs),
              kChannelCount)
        << "round " << round;
  }

  for (auto& channel : channels) {
    iree_async_proactor_unregister_relay(proactor, channel.relay);
    iree_async_notification_release(channel.sink);
    iree_async_notification_release(channel.source);
  }
  iree_async_proactor_release(proactor);
}

}  // namespace
