// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Buffers in the memory the CPU and the GPU share, Metal's
//! `storageModeShared`: the CPU writes the bytes the GPU reads, with no
//! copy between. Any thread can make one and fill it.
//!
//! A buffer is filled once, by the CPU or by copies from another buffer,
//! or it is written every frame.
//! One of the second kind holds its bytes once for each frame on its way
//! (`ring::FRAMES`), and a frame writes and reads its own.

use std::sync::Arc;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use super::device::{Device, Garbage, VulkanError};
use super::ring::{FRAMES, Frame};

/// What any offset into a buffer may have to be a multiple of, the most Vulkan lets a device ask for.
pub const OFFSET_ALIGNMENT: u64 = 256;

/// A buffer and its memory, with nothing that frees them.
pub(super) struct RawBuffer {
    pub raw: vk::Buffer,
    allocation: Allocation,
}

impl RawBuffer {
    fn new(device: &Device, name: &str, usage: vk::BufferUsageFlags, size: u64, location: MemoryLocation) -> Result<RawBuffer, VulkanError> {
        // Safety: the buffer is bound to memory of its own requirements, and freed here when it cannot be.
        unsafe {
            let raw = device.raw().create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).map_err(VulkanError::at(name))?;
            let requirements = device.raw().get_buffer_memory_requirements(raw);
            let allocation = device.allocator().allocate(&AllocationCreateDesc { name, requirements, location, linear: true, allocation_scheme: AllocationScheme::GpuAllocatorManaged });
            let buffer = match allocation {
                Ok(allocation) => RawBuffer { raw, allocation },
                Err(error) => {
                    device.raw().destroy_buffer(raw, None);
                    return Err(VulkanError::new(format!("{name}: {error}")));
                }
            };
            match device.raw().bind_buffer_memory(raw, buffer.allocation.memory(), buffer.allocation.offset()) {
                Ok(()) => Ok(buffer),
                Err(error) => {
                    buffer.destroy(device);
                    Err(VulkanError::at(name)(error))
                }
            }
        }
    }

    /// The bytes an image is filled from.
    pub fn staging(device: &Device, name: &str, contents: &[u8]) -> Result<RawBuffer, VulkanError> {
        let mut buffer = RawBuffer::new(device, name, vk::BufferUsageFlags::TRANSFER_SRC, contents.len() as u64, MemoryLocation::CpuToGpu)?;
        buffer.allocation.mapped_slice_mut().expect("the memory is the CPU's too")[..contents.len()].copy_from_slice(contents);
        Ok(buffer)
    }

    /// Safety: the GPU is done with it.
    pub unsafe fn destroy(self, device: &Device) {
        // Safety: the caller's word.
        unsafe { device.raw().destroy_buffer(self.raw, None) };
        if let Err(error) = device.allocator().free(self.allocation) {
            log::error!("a buffer's memory: {error}");
        }
    }
}

struct Inner {
    device: Arc<Device>,
    /// `None` once dropped.
    memory: Option<RawBuffer>,
    size: u64,
    /// The bytes from one frame's copy to the next, 0 for a buffer filled once.
    stride: u64,
}

/// A handle: its clones are the same buffer, which goes with the last of them.
#[derive(Clone)]
pub struct Buffer(Arc<Inner>);

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buffer({} bytes)", self.0.size)
    }
}

impl Buffer {
    fn new(device: &Arc<Device>, name: &str, usage: vk::BufferUsageFlags, size: u64, stride: u64, location: MemoryLocation) -> Result<Buffer, VulkanError> {
        let memory = RawBuffer::new(device, name, usage, if stride > 0 { stride * FRAMES as u64 } else { size }, location)?;
        Ok(Buffer(Arc::new(Inner { device: device.clone(), memory: Some(memory), size, stride })))
    }

    /// A buffer holding `contents`, which nothing writes again.
    pub fn with_contents(device: &Arc<Device>, name: &str, usage: vk::BufferUsageFlags, contents: &[u8]) -> Result<Buffer, VulkanError> {
        let buffer = Buffer::new(device, name, usage, contents.len().max(4) as u64, 0, MemoryLocation::CpuToGpu)?;
        // Safety: the buffer is this call's alone so far, and as long as its contents.
        unsafe { std::ptr::copy_nonoverlapping(contents.as_ptr(), buffer.mapped(), contents.len()) };
        Ok(buffer)
    }

    /// A buffer of `size` bytes written every frame it is read in (`Frame::write`), zero until then.
    pub fn per_frame(device: &Arc<Device>, name: &str, usage: vk::BufferUsageFlags, size: u64) -> Result<Buffer, VulkanError> {
        let size = size.max(16);
        let stride = size.next_multiple_of(OFFSET_ALIGNMENT);
        let buffer = Buffer::new(device, name, usage, size, stride, MemoryLocation::CpuToGpu)?;
        // Safety: as above, and the memory holds a copy for every frame.
        unsafe { std::ptr::write_bytes(buffer.mapped(), 0, (stride * FRAMES as u64) as usize) };
        Ok(buffer)
    }

    /// A buffer the GPU fills and the CPU reads.
    pub fn for_reading(device: &Arc<Device>, name: &str, size: u64) -> Result<Buffer, VulkanError> {
        Buffer::new(device, name, vk::BufferUsageFlags::TRANSFER_DST, size, 0, MemoryLocation::GpuToCpu)
    }

    fn memory(&self) -> &RawBuffer {
        self.0.memory.as_ref().expect("taken in drop alone")
    }

    fn mapped(&self) -> *mut u8 {
        self.memory().allocation.mapped_ptr().expect("the memory is the CPU's too").as_ptr().cast()
    }

    pub fn raw(&self) -> vk::Buffer {
        self.memory().raw
    }

    /// The bytes a frame reads of it.
    pub fn size(&self) -> u64 {
        self.0.size
    }

    pub(super) fn is_per_frame(&self) -> bool {
        self.0.stride > 0
    }

    /// Where the copy of the frame in `slot` starts.
    pub(super) fn offset(&self, slot: usize) -> u64 {
        self.0.stride * slot as u64
    }

    /// Where the bytes lie, for the tests: the GPU's own memory on a device that shares it.
    pub fn memory_flags(&self) -> vk::MemoryPropertyFlags {
        self.memory().allocation.memory_properties()
    }

    /// `count` bytes from `offset` of a buffer filled once, which the GPU
    /// only reads: the copy a working buffer is made of.
    pub fn bytes(&self, offset: u64, count: u64) -> Vec<u8> {
        assert!(!self.is_per_frame() && offset + count <= self.0.size, "{count} bytes at {offset} of a buffer of {}", self.0.size);
        // Safety: within the buffer's memory, mapped, which nothing writes after it is made.
        unsafe { std::slice::from_raw_parts(self.mapped().add(offset as usize), count as usize) }.to_vec()
    }

    /// What the GPU wrote into a buffer made `for_reading`. The GPU must be done.
    pub fn read(&self) -> Vec<u8> {
        // Safety: the memory is mapped and at least `size` bytes long.
        unsafe { std::slice::from_raw_parts(self.mapped(), self.0.size as usize) }.to_vec()
    }
}

/// The pieces of an immutable index buffer that a frame needs in one run.
/// Both handles stay live until recorded, then follow the frame's lifetime.
pub(crate) struct IndexCopy {
    source: Buffer,
    pub destination: Buffer,
    regions: Vec<vk::BufferCopy>,
}

impl IndexCopy {
    /// `source` was made with TRANSFER_SRC. The ranges are disjoint runs
    /// of its indices, in bytes, already in the order to draw them.
    pub(crate) fn new(name: &str, source: &Buffer, runs: impl Iterator<Item = std::ops::Range<u64>>) -> Result<Self, VulkanError> {
        let mut size = 0;
        let mut regions = Vec::new();
        for range in runs {
            if range.start >= range.end || range.end > source.size() {
                return Err(VulkanError::new(format!("{name}: an index run lies outside the buffer")));
            }
            let bytes = range.end - range.start;
            regions.push(vk::BufferCopy { src_offset: range.start, dst_offset: size, size: bytes });
            size += bytes;
        }
        if size == 0 || size > source.size() || source.is_per_frame() {
            return Err(VulkanError::new(format!("{name}: invalid index copy")));
        }
        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::INDEX_BUFFER;
        let destination = Buffer::new(&source.0.device, name, usage, size, 0, MemoryLocation::GpuOnly)?;
        Ok(Self { source: source.clone(), destination, regions })
    }
}

impl Frame {
    /// Fill the new buffers before either the shadows or the world reads
    /// their indices. The barrier covers all of this frame's copies.
    pub(crate) fn copy_indices(&self, device: &Device, copies: impl Iterator<Item = IndexCopy>) {
        let commands = self.commands();
        let mut copied = false;
        for copy in copies {
            // Safety: the source is immutable, the destination is new and the
            // byte ranges were checked on creation. Outside every render pass.
            unsafe { device.raw().cmd_copy_buffer(commands, copy.source.raw(), copy.destination.raw(), &copy.regions) };
            copied = true;
        }
        if copied {
            let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::INDEX_READ);
            // Safety: still recording, before the first index read.
            unsafe { device.raw().cmd_pipeline_barrier(commands, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::VERTEX_INPUT, vk::DependencyFlags::empty(), &[barrier], &[], &[]) };
        }
    }

    /// Writes `bytes` at `offset` of this frame's copy of a buffer made
    /// `per_frame`. The frames before it read theirs undisturbed, so what a
    /// frame reads it has to write, the same bytes or not.
    pub fn write(&self, buffer: &Buffer, offset: u64, bytes: &[u8]) {
        assert!(buffer.is_per_frame(), "a buffer filled once is not written again");
        assert!(offset + bytes.len() as u64 <= buffer.size(), "{} bytes at {offset} of a buffer of {}", bytes.len(), buffer.size());
        // Safety: within the frame's copy, which the GPU is done with and no other thread writes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.mapped().add((buffer.offset(self.slot()) + offset) as usize), bytes.len()) };
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Some(memory) = self.memory.take() {
            self.device.discard(Garbage::Buffer(memory));
        }
    }
}
