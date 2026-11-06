# Copyright 2019 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from typing import List
import iree.runtime
import iree.compiler

import ctypes
import gc
import weakref
import sys
import numpy as np
import threading
import time
import unittest


class NonDeviceHalTest(unittest.TestCase):
    def testMemoryEnums(self):
        print("MemoryType:", iree.runtime.MemoryType)
        print("HOST_VISIBLE:", int(iree.runtime.MemoryType.HOST_VISIBLE))

        # Enum and/or operations on BufferCompatibility.
        self.assertEqual(
            iree.runtime.BufferCompatibility.IMPORTABLE
            | iree.runtime.BufferCompatibility.EXPORTABLE,
            int(iree.runtime.BufferCompatibility.IMPORTABLE)
            | int(iree.runtime.BufferCompatibility.EXPORTABLE),
        )
        self.assertEqual(
            iree.runtime.BufferCompatibility.EXPORTABLE
            & iree.runtime.BufferCompatibility.EXPORTABLE,
            int(iree.runtime.BufferCompatibility.EXPORTABLE),
        )

        # Enum and/or operations on BufferUsage.
        self.assertEqual(
            iree.runtime.BufferUsage.TRANSFER | iree.runtime.BufferUsage.MAPPING,
            int(iree.runtime.BufferUsage.TRANSFER)
            | int(iree.runtime.BufferUsage.MAPPING),
        )
        self.assertEqual(
            iree.runtime.BufferUsage.TRANSFER & iree.runtime.BufferUsage.TRANSFER,
            int(iree.runtime.BufferUsage.TRANSFER),
        )

        # Enum and/or operations on MemoryAccess.
        self.assertEqual(
            iree.runtime.MemoryAccess.READ | iree.runtime.MemoryAccess.WRITE,
            int(iree.runtime.MemoryAccess.READ) | int(iree.runtime.MemoryAccess.WRITE),
        )
        self.assertEqual(
            iree.runtime.MemoryAccess.ALL & iree.runtime.MemoryAccess.READ,
            int(iree.runtime.MemoryAccess.READ),
        )

        # Enum and/or operations on MemoryType.
        self.assertEqual(
            iree.runtime.MemoryType.DEVICE_LOCAL | iree.runtime.MemoryType.HOST_VISIBLE,
            int(iree.runtime.MemoryType.DEVICE_LOCAL)
            | int(iree.runtime.MemoryType.HOST_VISIBLE),
        )
        self.assertEqual(
            iree.runtime.MemoryType.OPTIMAL & iree.runtime.MemoryType.OPTIMAL,
            int(iree.runtime.MemoryType.OPTIMAL),
        )

    def testElementTypeEnums(self):
        i8 = iree.runtime.HalElementType.INT_8
        i4 = iree.runtime.HalElementType.INT_4
        self.assertTrue(iree.runtime.HalElementType.is_byte_aligned(i8))
        self.assertFalse(iree.runtime.HalElementType.is_byte_aligned(i4))
        self.assertEqual(1, iree.runtime.HalElementType.dense_byte_count(i8))


class DeviceHalTest(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.device = iree.runtime.get_device("local-task")
        self.allocator = self.device.allocator
        gc.collect()

    def testTrim(self):
        self.allocator.trim()
        # Just running is sufficient.

    def testProfilingDefaults(self):
        self.device.begin_profiling()
        self.device.flush_profiling()
        self.device.end_profiling()
        # Just running is sufficient.

    def testProfilingRequiresSink(self):
        with self.assertRaisesRegex(ValueError, "profile sink"):
            self.device.begin_profiling(mode="queue-events")

    def testExternalCaptureUnsupported(self):
        with self.assertRaisesRegex(RuntimeError, "UNIMPLEMENTED"):
            self.device.begin_external_capture("renderdoc")

    def testStatistics(self):
        stats_dict = self.allocator.statistics
        stats_str = self.allocator.formatted_statistics
        if self.allocator.has_statistics:
            self.assertIn("host_bytes_peak", stats_dict)
            self.assertIn("host_bytes_allocated", stats_dict)
            self.assertIn("host_bytes_freed", stats_dict)
            self.assertIn("device_bytes_peak", stats_dict)
            self.assertIn("device_bytes_allocated", stats_dict)
            self.assertIn("device_bytes_freed", stats_dict)
            self.assertIn("HOST_LOCAL", stats_str)

    def testQueryCompatibility(self):
        compat = self.allocator.query_buffer_compatibility(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            intended_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=1024,
        )
        print("COMPAT:", compat)
        self.assertTrue(
            bool(compat & int(iree.runtime.BufferCompatibility.ALLOCATABLE)),
            "should be allocatable",
        )
        self.assertTrue(
            bool(compat & int(iree.runtime.BufferCompatibility.IMPORTABLE)),
            "should be importable",
        )
        self.assertTrue(
            bool(compat & int(iree.runtime.BufferCompatibility.EXPORTABLE)),
            "should be exportable",
        )

    def testHeapBuffersAreQueueCompatible(self):
        compat = self.allocator.query_buffer_compatibility(
            memory_type=iree.runtime.MemoryType.HOST_LOCAL
            | iree.runtime.MemoryType.DEVICE_VISIBLE,
            allowed_usage=iree.runtime.BufferUsage.TRANSFER,
            intended_usage=iree.runtime.BufferUsage.TRANSFER,
            allocation_size=64,
        )
        self.assertTrue(
            compat & int(iree.runtime.BufferCompatibility.QUEUE_HEAP_BUFFER)
        )
        self.assertTrue(compat & int(iree.runtime.BufferCompatibility.QUEUE_TRANSFER))

    def testAllocateBuffer(self):
        buffer = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=13,
        )
        print("BUFFER:", buffer)

    def testBufferViewConstructor(self):
        buffer = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=13,
        )
        bv = iree.runtime.HalBufferView(
            buffer, (1, 2), iree.runtime.HalElementType.INT_16
        )
        # NOTE: the exact bits set on type/usage/etc is implementation defined.
        self.assertEqual(
            repr(bv),
            "<HalBufferView (1, 2), element_type=0x10000010, 13 bytes (at offset 0 into 13), memory_type=DEVICE_LOCAL|HOST_VISIBLE, allowed_access=ALL, allowed_usage=TRANSFER|DISPATCH_STORAGE|MAPPING|MAPPING_PERSISTENT>",
        )
        self.assertEqual(4, bv.byte_length)

    def testBufferMap(self):
        buffer = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=13,
        )
        m = buffer.map()
        self.assertIsInstance(m, iree.runtime.MappedMemory)

    def testAllocateBufferCopy(self):
        ary = np.zeros([3, 4], dtype=np.int32) + 2
        buffer = self.allocator.allocate_buffer_copy(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            device=self.device,
            buffer=ary,
        )
        # NOTE: the exact bits set on type/usage/etc is implementation defined.
        self.assertEqual(
            repr(buffer),
            "<HalBuffer 48 bytes (at offset 0 into 48), memory_type=DEVICE_LOCAL|HOST_VISIBLE, allowed_access=ALL, allowed_usage=TRANSFER|DISPATCH_STORAGE|MAPPING|MAPPING_PERSISTENT>",
        )

    def testAllocateBufferViewCopy(self):
        ary = np.zeros([3, 4], dtype=np.int32) + 2
        buffer = self.allocator.allocate_buffer_copy(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            device=self.device,
            buffer=ary,
            element_type=iree.runtime.HalElementType.SINT_32,
        )
        # NOTE: the exact bits set on type/usage/etc is implementation defined.
        self.assertEqual(
            repr(buffer),
            "<HalBufferView (3, 4), element_type=0x20000011, 48 bytes (at offset 0 into 48), memory_type=DEVICE_LOCAL|HOST_VISIBLE, allowed_access=ALL, allowed_usage=TRANSFER|DISPATCH_STORAGE|MAPPING|MAPPING_PERSISTENT>",
        )

    def testAllocateBufferViewCopyFailureReleasesBuffer(self):
        ary = np.zeros(16, dtype=np.uint8)
        before = self.allocator.statistics
        # HAL buffer view creation rejects a view larger than its backing buffer.
        with self.assertRaisesRegex(IndexError, "exceeds backing buffer byte length"):
            self.allocator.allocate_buffer_copy(
                memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
                allowed_usage=iree.runtime.BufferUsage.DEFAULT,
                device=self.device,
                buffer=ary,
                element_type=iree.runtime.HalElementType.SINT_32,
            )
        if self.allocator.has_statistics:
            after = self.allocator.statistics
            self.assertGreater(
                sum(
                    after[f"{memory_type}_bytes_allocated"]
                    - before[f"{memory_type}_bytes_allocated"]
                    for memory_type in ("host", "device")
                ),
                0,
            )
            for memory_type in ("host", "device"):
                with self.subTest(memory_type=memory_type):
                    allocated = f"{memory_type}_bytes_allocated"
                    freed = f"{memory_type}_bytes_freed"
                    self.assertEqual(
                        after[allocated] - before[allocated],
                        after[freed] - before[freed],
                    )

    def testAllocateHostStagingBufferCopy(self):
        buffer = self.allocator.allocate_host_staging_buffer_copy(
            self.device, np.int32(0)
        )
        # NOTE: the exact bits set on type/usage/etc is implementation defined.
        self.assertEqual(
            repr(buffer),
            "<HalBuffer 4 bytes (at offset 0 into 4), memory_type=DEVICE_LOCAL|HOST_VISIBLE, allowed_access=ALL, allowed_usage=TRANSFER|MAPPING|MAPPING_PERSISTENT>",
        )

    def testImportHostAllocation(self):
        """import_host_allocation wraps numpy memory as a zero-copy HAL buffer."""
        data = np.zeros(16, dtype=np.float32)
        buffer = self.allocator.import_host_allocation(
            data,
            memory_type=int(
                iree.runtime.MemoryType.HOST_LOCAL
                | iree.runtime.MemoryType.DEVICE_VISIBLE
            ),
            allowed_usage=int(
                iree.runtime.BufferUsage.TRANSFER_TARGET
                | iree.runtime.BufferUsage.MAPPING_SCOPED
            ),
        )
        self.assertEqual(buffer.byte_length(), data.nbytes)
        del buffer
        np.testing.assert_array_equal(data, np.zeros(16, dtype=np.float32))

    def testImportHostAllocationZeroCopy(self):
        """DMA through an imported HAL buffer must be visible in the numpy array."""
        # Source: known pattern on-device.
        src_data = np.arange(16, dtype=np.float32)
        src_bv = iree.runtime.asdevicearray(self.device, src_data)
        src_buf = src_bv._buffer_view.get_buffer()

        # Destination: zeroed numpy array, imported as HAL buffer.
        dst_data = np.zeros(16, dtype=np.float32)
        dst_buf = self.allocator.import_host_allocation(
            dst_data,
            memory_type=int(
                iree.runtime.MemoryType.HOST_LOCAL
                | iree.runtime.MemoryType.DEVICE_VISIBLE
            ),
            allowed_usage=int(iree.runtime.BufferUsage.TRANSFER_TARGET),
        )

        # DMA src → dst and wait.
        sem = self.device.create_semaphore(0)
        self.device.queue_copy(
            src_buf,
            dst_buf,
            wait_semaphores=iree.runtime.HalFence.create_at(sem, 0),
            signal_semaphores=iree.runtime.HalFence.create_at(sem, 1),
        )
        iree.runtime.HalFence.create_at(sem, 1).wait()

        # The numpy array must see the DMA'd data (proves zero-copy).
        np.testing.assert_array_equal(dst_data, src_data)

    def testAsarrayRefcountBalanced(self):
        """MappedMemory.asarray() must not leak a reference on MappedMemory.

        The asarray binding uses py::keep_alive<0, 1>() to tie the returned
        array's lifetime to MappedMemory. This test verifies that deleting
        the array releases the reference cleanly.
        """
        data = np.arange(12, dtype=np.float32)
        buf_view = iree.runtime.asdevicearray(self.device, data)

        mapped = buf_view._buffer_view.map()
        before = sys.getrefcount(mapped)
        arr = mapped.asarray(buf_view.shape, np.dtype("float32"))
        # Delete arr so the memoryview and its managed buffer are fully
        # deallocated. Only a leaked PyBuffer_FillInfo ref (the bug)
        # would survive. Measuring after del makes the assertion
        # independent of Python-version differences in how
        # PyMemoryView_FromBuffer manages internal references.
        del arr
        after = sys.getrefcount(mapped)

        self.assertEqual(
            after,
            before,
            msg=f"MappedMemory refcount changed by {after - before} after "
            f"asarray()+del; likely missing PyBuffer_Release in numpy_interop.cc",
        )

    def testSemaphore(self):
        sem0 = self.device.create_semaphore(0)
        self.assertEqual(sem0.query(), 0)
        sem1 = self.device.create_semaphore(1)
        self.assertEqual(sem1.query(), 1)
        sem1.signal(2)
        self.assertEqual(sem1.query(), 2)

    def testSemaphoreSignal(self):
        sem = self.device.create_semaphore(0)
        self.assertFalse(sem.wait(1, deadline=0))
        sem.signal(1)
        self.assertTrue(sem.wait(1, deadline=0))

    def testSynchronousSemaphoreFailed(self):
        sem = self.device.create_semaphore(0)
        sem.fail("TEST FAILURE")
        with self.assertRaisesRegex(
            RuntimeError, "^synchronous semaphore failure.*TEST FAILURE"
        ):
            sem.wait(1, deadline=0)

    def testAsynchronousSemaphoreFailed(self):
        sem = self.device.create_semaphore(0)
        exceptions = []

        def run():
            print("SIGNALLING ASYNC FAILURE")
            time.sleep(0.2)
            sem.fail("TEST FAILURE")
            print("SIGNALLED")

        def wait():
            print("WAITING")
            try:
                sem.wait(1)
            except RuntimeError as e:
                exceptions.append(e)

        runner = threading.Thread(target=run)
        waiter = threading.Thread(target=wait)
        waiter.start()
        runner.start()
        waiter.join()
        runner.join()
        self.assertTrue(exceptions)
        print(exceptions)
        # Note: It is impossible to 100% guarantee that this sequences such as to
        # report an asynchronous vs synchronous failure, although we tip the odds in
        # this favor with the sleep in the signalling thread. Therefore, we do not
        # check the "asynchronous" vs "synchronous" message prefix to avoid flaky
        # test races.
        self.assertIn("TEST FAILURE", str(exceptions[0]))

    def testTrivialQueueAlloc(self):
        sem = self.device.create_semaphore(0)
        buf = self.device.queue_alloca(
            1024, wait_semaphores=[(sem, 0)], signal_semaphores=[(sem, 1)]
        )
        self.assertIsInstance(buf, iree.runtime.HalBuffer)
        self.device.queue_dealloca(
            buf, wait_semaphores=[(sem, 1)], signal_semaphores=[]
        )

    def testAllocAcceptsFences(self):
        # Also tests HalFence, HalFence.insert, HalFence.wait (infinite)
        sem = self.device.create_semaphore(0)
        fence0 = iree.runtime.HalFence(1)
        fence0.insert(sem, 0)
        fence1 = iree.runtime.HalFence(1)
        fence1.insert(sem, 1)
        fence2 = iree.runtime.HalFence(2)
        fence2.insert(sem, 2)
        buf = self.device.queue_alloca(
            1024, wait_semaphores=fence0, signal_semaphores=fence1
        )
        self.assertIsInstance(buf, iree.runtime.HalBuffer)
        self.device.queue_dealloca(
            buf, wait_semaphores=fence1, signal_semaphores=fence2
        )
        self.assertTrue(fence2.wait())
        self.assertEqual(sem.query(), 2)

    def testFenceCreateAt(self):
        sem = self.device.create_semaphore(0)
        fence = iree.runtime.HalFence.create_at(sem, 1)
        self.assertFalse(fence.wait(deadline=0))
        sem.signal(1)
        self.assertTrue(fence.wait(deadline=0))

    def testFenceSignal(self):
        sem = self.device.create_semaphore(0)
        fence = iree.runtime.HalFence.create_at(sem, 1)
        self.assertFalse(fence.wait(deadline=0))
        fence.signal()
        self.assertTrue(fence.wait(deadline=0))

    def testSynchronousFenceFailed(self):
        sem = self.device.create_semaphore(0)
        fence = iree.runtime.HalFence.create_at(sem, 1)
        fence.fail("TEST FAILURE")
        with self.assertRaisesRegex(
            RuntimeError, "^synchronous fence failure.*TEST FAILURE"
        ):
            fence.wait(deadline=0)

    def testAsynchronousFenceFailed(self):
        sem = self.device.create_semaphore(0)
        fence = iree.runtime.HalFence.create_at(sem, 1)
        exceptions = []

        def run():
            print("SIGNALLING ASYNC FAILURE")
            time.sleep(0.2)
            fence.fail("TEST FAILURE")
            print("SIGNALLED")

        def wait():
            print("WAITING")
            try:
                fence.wait()
            except RuntimeError as e:
                exceptions.append(e)

        runner = threading.Thread(target=run)
        waiter = threading.Thread(target=wait)
        waiter.start()
        runner.start()
        waiter.join()
        runner.join()
        self.assertTrue(exceptions)
        print(exceptions)
        # Note: It is impossible to 100% guarantee that this sequences such as to
        # report an asynchronous vs synchronous failure, although we tip the odds in
        # this favor with the sleep in the signalling thread. Therefore, we do not
        # check the "asynchronous" vs "synchronous" message prefix to avoid flaky
        # test races.
        self.assertIn("TEST FAILURE", str(exceptions[0]))

    def testFenceJoin(self):
        sem1 = self.device.create_semaphore(0)
        sem2 = self.device.create_semaphore(0)
        fence1 = iree.runtime.HalFence.create_at(sem1, 1)
        fence2 = iree.runtime.HalFence.create_at(sem2, 1)
        fence = iree.runtime.HalFence.join([fence1, fence2])
        self.assertEqual(fence.timepoint_count, 2)

    def testFenceInsert(self):
        sem1 = self.device.create_semaphore(0)
        sem2 = self.device.create_semaphore(0)
        fence = iree.runtime.HalFence(2)
        fence.insert(sem1, 1)
        self.assertEqual(fence.timepoint_count, 1)
        fence.insert(sem1, 2)
        self.assertEqual(fence.timepoint_count, 1)
        fence.insert(sem2, 2)
        self.assertEqual(fence.timepoint_count, 2)

    def testFenceExtend(self):
        sem1 = self.device.create_semaphore(0)
        sem2 = self.device.create_semaphore(0)
        fence = iree.runtime.HalFence(2)
        fence.insert(sem1, 1)
        self.assertEqual(fence.timepoint_count, 1)
        fence.extend(iree.runtime.HalFence.create_at(sem2, 2))
        self.assertEqual(fence.timepoint_count, 2)

    def testRoundTripQueueCopy(self):
        original_ary = np.zeros([3, 4], dtype=np.int32) + 2
        source_bv = self.allocator.allocate_buffer_copy(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            device=self.device,
            buffer=original_ary,
            element_type=iree.runtime.HalElementType.SINT_32,
        )
        source_buffer = source_bv.get_buffer()
        target_buffer = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=source_buffer.byte_length(),
        )
        sem = self.device.create_semaphore(0)
        self.device.queue_copy(
            source_buffer,
            target_buffer,
            wait_semaphores=iree.runtime.HalFence.create_at(sem, 0),
            signal_semaphores=iree.runtime.HalFence.create_at(sem, 1),
        )
        iree.runtime.HalFence.create_at(sem, 1).wait()
        copy_ary = target_buffer.map().asarray(original_ary.shape, original_ary.dtype)
        np.testing.assert_array_equal(original_ary, copy_ary)

    def testIncompatibleSizeQueueCopy(self):
        source_buffer = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=13,
        )
        target_buffer = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=12,
        )
        sem = self.device.create_semaphore(0)
        with self.assertRaisesRegex(ValueError, "length must be less than"):
            self.device.queue_copy(
                source_buffer,
                target_buffer,
                wait_semaphores=iree.runtime.HalFence.create_at(sem, 0),
                signal_semaphores=iree.runtime.HalFence.create_at(sem, 1),
            )

    def testCommandBufferStartsByDefault(self):
        cb = iree.runtime.HalCommandBuffer(self.device)
        with self.assertRaisesRegex(RuntimeError, "FAILED_PRECONDITION"):
            cb.begin()
        cb = iree.runtime.HalCommandBuffer(self.device, begin=False)
        cb.begin()

    def testCommandBufferCopy(self):
        # Doesn't test much but that calls succeed.
        cb = iree.runtime.HalCommandBuffer(self.device)
        buffer1 = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=13,
        )
        buffer2 = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=13,
        )
        cb.copy(buffer1, buffer2, end=True)
        with self.assertRaisesRegex(RuntimeError, "FAILED_PRECONDITION"):
            cb.end()

    def testCommandBufferFill(self):
        # Doesn't test much but that calls succeed.
        cb = iree.runtime.HalCommandBuffer(self.device)
        buffer1 = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=12,
        )
        cb.fill(buffer1, np.int32(1), 0, 12, end=True)
        with self.assertRaisesRegex(RuntimeError, "FAILED_PRECONDITION"):
            cb.end()

    def testCommandBufferExecute(self):
        # Doesn't test much but that calls succeed.
        cb = iree.runtime.HalCommandBuffer(self.device)
        buffer1 = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=12,
        )
        cb.fill(buffer1, np.int32(1), 0, 12, end=True)

        sem = self.device.create_semaphore(0)
        self.device.queue_execute(
            cb, wait_semaphores=[(sem, 0)], signal_semaphores=[(sem, 1)]
        )
        iree.runtime.HalFence.create_at(sem, 1).wait()

    def testCommandBufferExecuteAcceptsFence(self):
        # Doesn't test much but that calls succeed.
        cb = iree.runtime.HalCommandBuffer(self.device)
        buffer1 = self.allocator.allocate_buffer(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            allocation_size=12,
        )
        cb.fill(buffer1, np.int32(1), 0, 12, end=True)

        sem = self.device.create_semaphore(0)
        self.device.queue_execute(
            cb,
            wait_semaphores=iree.runtime.HalFence.create_at(sem, 0),
            signal_semaphores=iree.runtime.HalFence.create_at(sem, 1),
        )
        iree.runtime.HalFence.create_at(sem, 1).wait()


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class _TrackedDLPack:
    """Keep NumPy's ownership while exposing metadata and counting releases."""

    def __init__(self, array):
        self.capsule = array.__dlpack__()
        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        get_pointer.restype = ctypes.c_void_p
        managed = ctypes.cast(
            get_pointer(self.capsule, b"dltensor"), ctypes.POINTER(_DLManagedTensor)
        ).contents
        self.tensor = managed.dl_tensor
        deleter_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        original_deleter = deleter_type(managed.deleter)
        self.releases = releases = []

        def release(pointer):
            releases.append(pointer)
            original_deleter(pointer)

        # The callback must outlive the imported HAL buffer.
        self.deleter = deleter_type(release)
        managed.deleter = ctypes.cast(self.deleter, ctypes.c_void_p).value


class DeviceDLPackTest(unittest.TestCase):
    """Tests low level DLPack import/export against the CPU HAL backend.

    This test leverages the fact that numpy is a reasonable dlpack
    producer/consumer. It has the caveat that our low level support does not
    allow import of non page aligned data, so we have to take some extra
    steps to prep it. For pure CPU/Numpy import/export, we have better
    supported paths than this, but we leverage it here for its testing
    value, as it exercises code paths that are otherwise only accessible
    on devices.
    """

    def setUp(self):
        super().setUp()
        self.device = iree.runtime.get_device("local-task")
        self.allocator = self.device.allocator
        gc.collect()

    def importTracked(self, tracked, access=None):
        if access is None:
            access = iree.runtime.MemoryAccess.READ | iree.runtime.MemoryAccess.WRITE
        return self.device.from_dlpack_capsule(
            tracked.capsule,
            memory_type=iree.runtime.MemoryType.HOST_LOCAL
            | iree.runtime.MemoryType.DEVICE_VISIBLE,
            memory_access=iree.runtime.MemoryAccess.UNALIGNED | access,
        )

    def exportArray(self, buffer_view):
        capsule = self.device.create_dlpack_capsule(buffer_view, 1, 0)

        class Producer:
            def __dlpack__(self, stream=None):
                return capsule

            def __dlpack_device__(self):
                return (1, 0)

        return np.from_dlpack(Producer())

    def testUnalignedOffsetAliasesAndLifetime(self):
        source = np.arange(7, dtype=np.int32)
        source_ref = weakref.ref(source)
        tracked = _TrackedDLPack(source)
        tracked.tensor.byte_offset = source.itemsize
        tracked.tensor.shape[0] = 6
        imported = self.importTracked(tracked)
        mapped = imported.map().asarray([6], np.dtype(np.int32))
        np.testing.assert_array_equal(mapped, np.arange(1, 7))
        self.assertTrue(np.shares_memory(mapped, source))
        mapped[0] = 42
        self.assertEqual(source[1], 42)
        exported = self.exportArray(imported)
        self.assertTrue(np.shares_memory(exported, source))
        del mapped, imported, source
        gc.collect()
        self.assertIsNotNone(source_ref())
        self.assertEqual(tracked.releases, [])
        np.testing.assert_array_equal(exported, [42, 2, 3, 4, 5, 6])
        del exported
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)
        self.assertIsNone(source_ref())

    def testReadOnlyImportPreservesAccess(self):
        source = np.arange(6, dtype=np.int32)
        tracked = _TrackedDLPack(source)
        imported = self.importTracked(tracked, iree.runtime.MemoryAccess.READ)
        mapped_memory = imported.map()
        mapped = mapped_memory.asarray(source.shape, source.dtype)
        self.assertTrue(memoryview(mapped_memory).readonly)
        self.assertFalse(mapped.flags.writeable)
        with self.assertRaisesRegex(ValueError, "read-only"):
            mapped[0] = 99
        with self.assertRaises(ValueError):
            mapped.setflags(write=True)
        np.testing.assert_array_equal(mapped, source)
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.device.create_dlpack_capsule(imported, 1, 0)
        del mapped, mapped_memory, imported
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

    def testReadOnlyMappingIgnoresAccessBypassFlag(self):
        source = np.arange(6, dtype=np.int32)
        tracked = _TrackedDLPack(source)
        # The internal ANY flag must not grant permissions on an imported buffer.
        imported = self.importTracked(
            tracked, iree.runtime.MemoryAccess.READ | (1 << 5)
        )
        mapped_memory = imported.map()
        mapped = mapped_memory.asarray(source.shape, source.dtype)
        self.assertTrue(memoryview(mapped_memory).readonly)
        self.assertFalse(mapped.flags.writeable)
        np.testing.assert_array_equal(mapped, source)
        self.assertTrue(np.shares_memory(mapped, source))
        del mapped, mapped_memory, imported
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

    def testDLPackExportRequiresReadWriteDespiteAccessBypassFlag(self):
        any_access = 1 << 5  # Internal access-request flag, not a public enum.
        for access in (
            iree.runtime.MemoryAccess.READ | any_access,
            iree.runtime.MemoryAccess.WRITE | any_access,
        ):
            with self.subTest(access=access):
                tracked = _TrackedDLPack(np.arange(6, dtype=np.int32))
                imported = self.importTracked(tracked, access)
                with self.assertRaisesRegex(
                    ValueError,
                    "Legacy dlpack cannot preserve read-only or write-only buffer access",
                ):
                    self.device.create_dlpack_capsule(imported, 1, 0)
                del imported
                gc.collect()
                self.assertEqual(len(tracked.releases), 1)

    def testDoubleConsumptionReleasesOnce(self):
        tracked = _TrackedDLPack(np.arange(6, dtype=np.int32))
        imported = self.importTracked(tracked)
        with self.assertRaisesRegex(ValueError, "incorrect name"):
            self.importTracked(tracked)
        self.assertEqual(tracked.releases, [])
        del imported
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

    def testNoncontiguousFailureReleasesOnce(self):
        source = np.arange(12, dtype=np.int32).reshape(3, 4)[:, ::2]
        tracked = _TrackedDLPack(source)
        with self.assertRaisesRegex(ValueError, "strided"):
            self.importTracked(tracked)
        self.assertEqual(len(tracked.releases), 1)
        with self.assertRaisesRegex(ValueError, "incorrect name"):
            self.importTracked(tracked)
        np.testing.assert_array_equal(source, [[0, 2], [4, 6], [8, 10]])
        del tracked.capsule
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

    def testAllocatorFailureReleasesOnce(self):
        tracked = _TrackedDLPack(np.arange(6, dtype=np.int32))
        tracked.tensor.byte_offset = 1
        tracked.tensor.shape[0] = 5
        with self.assertRaisesRegex(IndexError, "align"):
            self.device.from_dlpack_capsule(
                tracked.capsule,
                memory_type=iree.runtime.MemoryType.HOST_LOCAL
                | iree.runtime.MemoryType.DEVICE_VISIBLE,
            )
        self.assertEqual(len(tracked.releases), 1)
        del tracked.capsule
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

    def testUnconsumedCapsulesReleaseOnce(self):
        tracked = _TrackedDLPack(np.arange(6, dtype=np.int32))
        del tracked.capsule
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

        source = np.arange(6, dtype=np.int32)
        source_ref = weakref.ref(source)
        tracked = _TrackedDLPack(source)
        imported = self.importTracked(tracked)
        exported_capsule = self.device.create_dlpack_capsule(imported, 1, 0)
        del imported, source
        gc.collect()
        self.assertEqual(tracked.releases, [])
        self.assertIsNotNone(source_ref())
        del exported_capsule
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)
        self.assertIsNone(source_ref())

    def testEmptyTensorIgnoresStridesAndSizePrefixes(self):
        for shape in ((2**59, 0), (0, 2**59), (2, 0, 3)):
            with self.subTest(shape=shape):
                tracked = _TrackedDLPack(np.empty(shape, dtype=np.int32))
                strides = (ctypes.c_int64 * len(shape))(*([-42] * len(shape)))
                tracked.tensor.strides = strides
                imported = self.importTracked(tracked)
                self.assertEqual(imported.byte_length, 0)
                self.assertEqual(tuple(imported.shape), shape)
                mapped = imported.map().asarray(shape, np.dtype(np.int32))
                self.assertEqual(mapped.shape, shape)
                self.assertEqual(mapped.size, 0)
                del mapped, imported
                gc.collect()
                self.assertEqual(len(tracked.releases), 1)

    def testInvalidMetadataReleasesOnce(self):
        def negative_rank(tensor):
            tensor.ndim = -1

        def missing_shape(tensor):
            tensor.shape = None

        def negative_dimension(tensor):
            tensor.shape[0] = -1

        def overflowing_size(tensor):
            tensor.shape[0] = 2**62

        def overflowing_offset(tensor):
            tensor.byte_offset = 2**64 - 1

        def missing_data(tensor):
            tensor.data = None

        def empty_dtype(tensor):
            tensor.dtype.bits = 0

        cases = [
            (negative_rank, "rank"),
            (missing_shape, "shape"),
            (negative_dimension, "dimension"),
            (overflowing_size, "size"),
            (overflowing_offset, "offset"),
            (missing_data, "data"),
            (empty_dtype, "bits"),
        ]
        for mutate, message in cases:
            with self.subTest(case=mutate.__name__):
                tracked = _TrackedDLPack(np.arange(6, dtype=np.int32))
                mutate(tracked.tensor)
                with self.assertRaisesRegex(ValueError, message):
                    self.importTracked(tracked)
                self.assertEqual(len(tracked.releases), 1)
                del tracked.capsule
                gc.collect()
                self.assertEqual(len(tracked.releases), 1)

    def testDiscardExportPreservesContents(self):
        source = np.arange(6, dtype=np.int32)
        tracked = _TrackedDLPack(source)
        imported = self.importTracked(tracked, iree.runtime.MemoryAccess.ALL)
        exported = self.exportArray(imported)
        np.testing.assert_array_equal(exported, source)
        np.testing.assert_array_equal(source, np.arange(6))
        self.assertTrue(np.shares_memory(exported, source))
        del imported, exported
        gc.collect()
        self.assertEqual(len(tracked.releases), 1)

    def roundtrip(self, input_array, element_type):
        # We have top copy the input array into our own buffer to ensure
        # alignment (dlpack import/export require aligned data).
        orig_bv = self.allocator.allocate_buffer_copy(
            memory_type=iree.runtime.MemoryType.DEVICE_LOCAL,
            allowed_usage=iree.runtime.BufferUsage.DEFAULT,
            device=self.device,
            buffer=input_array,
            element_type=element_type,
        )
        aligned_input_array = orig_bv.map().asarray(
            input_array.shape, input_array.dtype
        )

        # Export the __dlpack__ capsule from numpy, which should be a plain
        # view over the buffer we originally allocated (therefore, aligned
        # and importable).
        input_capsule = aligned_input_array.__dlpack__()
        aligned_input_array = None
        gc.collect()
        imported_bv = self.device.from_dlpack_capsule(input_capsule)

        # Export a capsule from this imported buffer view and create a new
        # array out of it.
        class DummyProducer:
            def __dlpack__(_, stream=None):
                capsule = self.device.create_dlpack_capsule(imported_bv, 1, 0)
                return capsule

            def __dlpack_device__(self):
                return (1, 0)  # CPU, id 0

        reimported_array = np.from_dlpack(DummyProducer())
        imported_bv = None
        gc.collect()
        np.testing.assert_array_equal(input_array, reimported_array)

    def testImportExportF64(self):
        self.roundtrip(np.random.rand(3, 4), iree.runtime.HalElementType.FLOAT_64)

    def testImportExportF32(self):
        self.roundtrip(
            np.random.rand(3, 4, 16, 32, 1, 5, 2).astype(np.float32),
            iree.runtime.HalElementType.FLOAT_32,
        )

    def testImportExportF16(self):
        self.roundtrip(
            np.random.rand(3, 4).astype(np.float16),
            iree.runtime.HalElementType.FLOAT_16,
        )

    def testImportExportSI8(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.int8),
            iree.runtime.HalElementType.SINT_8,
        )

    def testImportExportSI16(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.int16),
            iree.runtime.HalElementType.SINT_16,
        )

    def testImportExportSI32(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.int32),
            iree.runtime.HalElementType.SINT_32,
        )

    def testImportExportSI64(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.int64),
            iree.runtime.HalElementType.SINT_64,
        )

    def testImportExportUI8(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.uint8),
            iree.runtime.HalElementType.UINT_8,
        )

    def testImportExportUI16(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.uint16),
            iree.runtime.HalElementType.UINT_16,
        )

    def testImportExportUI32(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.uint32),
            iree.runtime.HalElementType.UINT_32,
        )

    def testImportExportUI64(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.uint64),
            iree.runtime.HalElementType.UINT_64,
        )

    def testImportExportBool(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.bool_),
            iree.runtime.HalElementType.BOOL_8,
        )

    def testImportExportUI64(self):
        self.roundtrip(
            (np.random.rand(3, 4) * 255.0).astype(np.uint64),
            iree.runtime.HalElementType.UINT_64,
        )

    def testImportExportComplex64(self):
        shape = (3, 1, 5, 6, 12, 2, 3)
        self.roundtrip(
            np.random.uniform(-1, 1, shape) + 1.0j * np.random.uniform(-1, 1, shape),
            iree.runtime.HalElementType.COMPLEX_64,
        )

    def testImportExportComplex64(self):
        shape = (3, 1, 5, 6, 12, 2, 3)
        self.roundtrip(
            (
                np.random.uniform(-1, 1, shape) + 1.0j * np.random.uniform(-1, 1, shape)
            ).astype(np.complex128),
            iree.runtime.HalElementType.COMPLEX_64,
        )


class HalModuleDebugSinkTest(unittest.TestCase):
    COMPILED_TRACE_TENSOR: bytes

    @classmethod
    def compile_trace_tensor(cls):
        if not hasattr(cls, "COMPILED_TRACE_TENSOR"):
            cls.COMPILED_TRACE_TENSOR = iree.compiler.compile_str(
                """
                func.func @trace_args(%arg0: tensor<2xi32>, %arg1: tensor<3xi32>) {
                    flow.tensor.trace "debug_sink_test" = [
                        %arg0: tensor<2xi32>,
                        %arg1: tensor<3xi32>
                    ]
                    return
                }
                """,
                target_backends=iree.compiler.core.DEFAULT_TESTING_BACKENDS,
            )
        return cls.COMPILED_TRACE_TENSOR

    def testHalModuleBufferViewTraceCallback(self):
        """Check that the trace tensor callback gets called with the expected
        arguments."""
        program_bytes = HalModuleDebugSinkTest.compile_trace_tensor()

        arg0 = np.array([1, 2], dtype=np.int32)
        arg1 = np.array([3, 4, 5], dtype=np.int32)

        callback_key: str = None
        callback_buffer_views = None

        def callback(key: str, buffer_views: List[iree.runtime.HalBufferView]):
            nonlocal callback_key
            callback_key = key
            nonlocal callback_buffer_views
            callback_buffer_views = buffer_views

        instance = iree.runtime.VmInstance()
        device = iree.runtime.get_device(iree.compiler.core.DEFAULT_TESTING_DRIVER)
        hal_module = iree.runtime.create_hal_module(
            instance, device, debug_sink=iree.runtime.HalModuleDebugSink(callback)
        )
        program_module = iree.runtime.VmModule.copy_buffer(instance, program_bytes)
        context = iree.runtime.VmContext(instance)
        context.register_modules([hal_module, program_module])
        fn = program_module.lookup_function("trace_args")
        fn_invoker = iree.runtime.FunctionInvoker(context, device, fn)
        fn_invoker(arg0, arg1)

        assert callback_key == "debug_sink_test"
        assert len(callback_buffer_views) == 2
        actual_arg0 = iree.runtime.DeviceArray(
            device, callback_buffer_views[0]
        ).to_host()
        actual_arg1 = iree.runtime.DeviceArray(
            device, callback_buffer_views[1]
        ).to_host()
        np.testing.assert_equal(actual_arg0, arg0)
        np.testing.assert_equal(actual_arg1, arg1)

    def testNoneHalModuleDebugSink(self):
        device = iree.runtime.get_device(iree.compiler.core.DEFAULT_TESTING_DRIVER)
        instance = iree.runtime.VmInstance()
        hal_module = iree.runtime.create_hal_module(
            instance,
            device,
            debug_sink=None,
        )

    def testExceptionInHalModuleBufferViewTraceCallback(self):
        """When an exception occurs in the callback check that it properly propagates
        through the bindings and results in a IREE module function failed invocation.
        """
        program_bytes = HalModuleDebugSinkTest.compile_trace_tensor()

        arg0 = np.array([1, 2], dtype=np.int32)
        arg1 = np.array([3, 4, 5], dtype=np.int32)

        device = iree.runtime.get_device(iree.compiler.core.DEFAULT_TESTING_DRIVER)

        class TestException(Exception):
            def __init__(self, msg: str):
                super().__init__(msg)

        def callback(key: str, buffer_views: List[iree.runtime.HalBufferView]):
            raise TestException("This is a test exception")

        instance = iree.runtime.VmInstance()
        hal_module = iree.runtime.create_hal_module(
            instance, device, debug_sink=iree.runtime.HalModuleDebugSink(callback)
        )
        program_module = iree.runtime.VmModule.copy_buffer(instance, program_bytes)
        context = iree.runtime.VmContext(instance)
        context.register_modules([hal_module, program_module])
        fn = program_module.lookup_function("trace_args")
        fn_invoker = iree.runtime.FunctionInvoker(context, device, fn)
        # TODO: once IREE status chains messages test for the actual message we raise
        # within the callback.
        self.assertRaisesRegex(RuntimeError, "UNKNOWN", fn_invoker, arg0, arg1)

    def testHalModuleBufferViewTraceCallbackReferencingItselfDoesNotLeak(self):
        """Check that if we do not hold reference to the HAL module or VM context,
        but we hold a reference to the debug sink in the callback, the callback object
        does not leak.
        """
        is_callback_destroyed: bool = False

        class Callback:
            def __del__(self):
                nonlocal is_callback_destroyed
                is_callback_destroyed = True

            def __call__(
                self, key: str, buffer_views: List[iree.runtime.HalBufferView]
            ):
                pass

        callback = Callback()
        debug_sink = iree.runtime.HalModuleDebugSink(callback)
        setattr(callback, "debug_sink", debug_sink)

        device = iree.runtime.get_device(iree.compiler.core.DEFAULT_TESTING_DRIVER)

        vm_instance = iree.runtime.VmInstance()
        hal_module = iree.runtime.create_hal_module(
            vm_instance,
            device,
            debug_sink=debug_sink,
        )
        vm_context = iree.runtime.VmContext(vm_instance)
        vm_context.register_modules([hal_module])
        assert not is_callback_destroyed

        del callback
        del debug_sink
        del hal_module
        del vm_instance
        del vm_context
        gc.collect()
        assert is_callback_destroyed


if __name__ == "__main__":
    unittest.main()
