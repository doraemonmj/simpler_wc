/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <thread>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/platform_regs.h"
#include "runtime.h"
#include "scheduler/scheduler_context.h"

namespace {
const DumpMetaBuffer *winner_buffer;
unsigned retirement_calls;
}  // namespace

uint64_t platform_aicore_exit_deadline() { return UINT64_MAX; }
uint64_t read_reg(uint64_t, RegId) { return 0; }
void AsyncWaitList::log_diagnostics(AICoreCompletionMailbox *, const char *) {}
int32_t
platform_retire_aicore_group(const AicoreExitTarget *, size_t count, uint64_t, bool *released, AicoreExitReadiness) {
    EXPECT_EQ(count, 1u);
    EXPECT_EQ(winner_buffer->count, 1u);
    std::fill_n(released, count, true);
    ++retirement_calls;
    return 0;
}

class SchedulerContextTestPeer {
public:
    static void prepare(
        SchedulerContext &ctx, SchedulerState &scheduler, SharedMemoryHeader &header, ChipTaskSlotState &slot,
        uint64_t &callable
    ) {
        ctx.sched_ = &scheduler;
        scheduler.sm_header = &header;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r)
            scheduler.ring_sched_states[r].ring = &header.rings[r];
        ctx.func_id_to_addr_ = &callable;
        ctx.func_id_to_addr_count_ = 1;
        ctx.cores_total_num_ = 1;
        ctx.core_exec_states_[0].running_slot_state = &slot;
        ctx.core_exec_states_[0].reg_addr = 1;
        ctx.retirement_state_[0] = SchedulerContext::RETIREMENT_READY;
    }
    static void latch_and_wait_for_peer(
        SchedulerContext &ctx, SharedMemoryHeader &header, std::promise<void> &latched, std::future<void> retired
    ) {
        EXPECT_TRUE(SchedulerContext::latch_scheduler_error(&header, 0, SIMPLER_ERROR_SCHEDULER_TIMEOUT));
        latched.set_value();
        retired.wait();
        EXPECT_FALSE(ctx.begin_emergency_shutdown());
    }
    static int32_t deadline(SchedulerContext &ctx, int32_t lane, SharedMemoryHeader &header, Runtime &runtime) {
        return ctx.handle_timeout_exit(lane, &header, &runtime, 1, 0, 0);
    }
};

TEST(TimeoutShutdownDump, SecondThreadDumpsRunningOutputBeforeRetirement) {
    constexpr int lanes = 2;
    auto buffers = std::make_unique<DumpMetaBuffer[]>(lanes);
    uint32_t arenas[lanes]{};
    const size_t bytes = (calc_dump_data_size(lanes) + 63) / 64 * 64;
    std::unique_ptr<void, decltype(&std::free)> shared(std::aligned_alloc(64, bytes), &std::free);
    ASSERT_NE(shared, nullptr);
    std::memset(shared.get(), 0, bytes);
    auto *dump_header = get_dump_header(shared.get());
    dump_header->magic = ARGS_DUMP_MAGIC;
    dump_header->num_dump_threads = lanes;
    for (int i = 0; i < lanes; ++i) {
        auto *state = get_dump_buffer_state(shared.get(), i);
        state->free_queue.buffer_ptrs[0] = reinterpret_cast<uint64_t>(&buffers[i]);
        state->free_queue.tail = 1;
        state->arena_base = reinterpret_cast<uint64_t>(&arenas[i]);
        state->arena_size = sizeof(arenas[i]);
    }
    set_dump_args_enabled(true);
    set_platform_dump_base(reinterpret_cast<uint64_t>(shared.get()));
    dump_args_init(lanes, DumpArgsLevel::FULL);
    winner_buffer = &buffers[1];
    retirement_calls = 0;

    auto ctx = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    SharedMemoryHeader header{};
    Runtime runtime;
    const ArgDirection direction = ArgDirection::OUT;
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(&direction, 1, nullptr, 0);
    uint64_t addr = reinterpret_cast<uint64_t>(callable.data());
    uint32_t output = 42;
    TaskDescriptor task{};
    task.task_id = TaskId::make(0, 9);
    TaskPayload payload{};
    payload.tensor_count = 1;
    auto &tensor = payload.tensors[0];
    tensor.buffer.addr = reinterpret_cast<uint64_t>(&output);
    tensor.dtype = DataType::UINT32;
    tensor.ndims = 1;
    tensor.shapes[0] = tensor.strides[0] = 1;
    ChipTaskSlotState slot{};
    slot.bind_buffers(&payload, &task);
    slot.active_mask = LaneMask::aic();
    SchedulerContextTestPeer::prepare(*ctx, *scheduler, header, slot, addr);

    std::promise<void> latched, retired;
    std::thread first([&] {
        SchedulerContextTestPeer::latch_and_wait_for_peer(*ctx, header, latched, retired.get_future());
    });
    latched.get_future().wait();
    int32_t lane = 1;
    EXPECT_EQ(platform_aicpu_affinity_bind_thread(&lane), 0);
    EXPECT_EQ(SchedulerContextTestPeer::deadline(*ctx, lane, header, runtime), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    platform_aicpu_affinity_bind_thread(nullptr);
    retired.set_value();
    first.join();

    EXPECT_EQ(retirement_calls, 1u);
    EXPECT_EQ(buffers[0].count, 0u);
    EXPECT_EQ(buffers[1].count, 1u);
    EXPECT_EQ(buffers[1].records[0].task_id, task.task_id);
    EXPECT_EQ(arenas[1], output);
    set_platform_dump_base(0);
    set_dump_args_enabled(false);
}
