// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Buffers in the memory the CPU and the GPU share, Metal's
//! `storageModeShared`: the CPU writes the bytes the GPU reads, with no
//! copy between. Any thread can make one and fill it.

use std::sync::Arc;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use crate::device::{Device, VulkanError};

pub struct Buffer {
    device: Arc<Device>,
    raw: vk::Buffer,
    size: u64,
    allocation: Option<Allocation>,
}

impl Buffer {
    /// A buffer holding `contents`.
    pub fn with_contents(device: &Arc<Device>, name: &str, usage: vk::BufferUsageFlags, contents: &[u8]) -> Result<Buffer, VulkanError> {
        let mut buffer = Buffer::new(device, name, usage, contents.len() as u64, MemoryLocation::CpuToGpu)?;
        buffer.write(0, contents);
        Ok(buffer)
    }

    /// A buffer the GPU fills and the CPU reads.
    pub fn for_reading(device: &Arc<Device>, name: &str, size: u64) -> Result<Buffer, VulkanError> {
        Buffer::new(device, name, vk::BufferUsageFlags::TRANSFER_DST, size, MemoryLocation::GpuToCpu)
    }

    fn new(device: &Arc<Device>, name: &str, usage: vk::BufferUsageFlags, size: u64, location: MemoryLocation) -> Result<Buffer, VulkanError> {
        let size = size.max(4);
        // Safety: the buffer is bound to memory of its own requirements, and `Buffer` frees both.
        unsafe {
            let raw = device.raw().create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).map_err(VulkanError::at(name))?;
            // Made whole before anything can fail, so that a failure frees what there is.
            let mut buffer = Buffer { device: device.clone(), raw, size, allocation: None };
            let requirements = device.raw().get_buffer_memory_requirements(raw);
            let allocation = device
                .allocator()
                .lock()
                .expect("the allocator")
                .allocate(&AllocationCreateDesc { name, requirements, location, linear: true, allocation_scheme: AllocationScheme::GpuAllocatorManaged })
                .map_err(|error| VulkanError(format!("{name}: {error}")))?;
            let (memory, offset) = (allocation.memory(), allocation.offset());
            buffer.allocation = Some(allocation);
            device.raw().bind_buffer_memory(raw, memory, offset).map_err(VulkanError::at(name))?;
            Ok(buffer)
        }
    }

    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Where the bytes lie, for the tests: the GPU's own memory on a device that shares it.
    pub fn memory_flags(&self) -> vk::MemoryPropertyFlags {
        self.allocation.as_ref().expect("a buffer's memory").memory_properties()
    }

    /// Writes `bytes` at `offset`. The GPU must not be reading them.
    pub fn write(&mut self, offset: usize, bytes: &[u8]) {
        let mapped = self.allocation.as_mut().and_then(|allocation| allocation.mapped_slice_mut()).expect("the memory is the CPU's too");
        mapped[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    pub fn bytes(&self) -> &[u8] {
        &self.allocation.as_ref().and_then(|allocation| allocation.mapped_slice()).expect("the memory is the CPU's too")[..self.size as usize]
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // Safety: the owner drops a buffer once the GPU is done with it.
        unsafe { self.device.raw().destroy_buffer(self.raw, None) };
        if let Some(allocation) = self.allocation.take()
            && let Err(error) = self.device.allocator().lock().expect("the allocator").free(allocation)
        {
            log::error!("a buffer's memory: {error}");
        }
    }
}
