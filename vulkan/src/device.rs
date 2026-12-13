// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The instance, the device and its one queue, shared by everything made of them.

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::{ext, khr, vk};
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};

/// What Vulkan refused, and at what.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanError(pub String);

impl std::fmt::Display for VulkanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VulkanError {}

impl VulkanError {
    pub fn at(what: &str) -> impl Fn(vk::Result) -> VulkanError + '_ {
        move |result| VulkanError(format!("{what}: {result}"))
    }
}

const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// The device the engine draws with. Everything made of it holds it, so it goes last.
pub struct Device {
    allocator: Option<Mutex<Allocator>>,
    queue: Mutex<vk::Queue>,
    pub queue_family: u32,
    pub name: String,
    pub is_validated: bool,
    raw: ash::Device,
    physical: vk::PhysicalDevice,
    messenger: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// What the validation layer complained of, for the tests. Boxed: the messenger holds its address.
    complaints: Box<AtomicU64>,
    instance: ash::Instance,
    _entry: ash::Entry,
}

unsafe extern "system" fn validation_message(_severity: vk::DebugUtilsMessageSeverityFlagsEXT, _kind: vk::DebugUtilsMessageTypeFlagsEXT, data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, complaints: *mut c_void) -> vk::Bool32 {
    // Safety: the layer hands a live message, and `complaints` is the device's own counter, which outlives the messenger.
    unsafe {
        (*complaints.cast::<AtomicU64>()).fetch_add(1, Ordering::Relaxed);
        if !(*data).p_message.is_null() {
            log::error!("Vulkan validation: {}", CStr::from_ptr((*data).p_message).to_string_lossy());
        }
    }
    vk::FALSE
}

impl Device {
    /// The device of this machine, integrated before discrete. With
    /// `validated` the Khronos validation layer checks every call, where it is installed.
    pub fn new(validated: bool) -> Result<Arc<Device>, VulkanError> {
        // Safety: the calls below follow Vulkan's order, and what they make is destroyed in `drop`.
        unsafe {
            let entry = ash::Entry::load().map_err(|error| VulkanError(format!("no Vulkan here: {error}")))?;
            let layers = entry.enumerate_instance_layer_properties().map_err(VulkanError::at("the layers"))?;
            let is_validated = validated && layers.iter().any(|layer| layer.layer_name_as_c_str() == Ok(VALIDATION_LAYER));
            let offered = entry.enumerate_instance_extension_properties(None).map_err(VulkanError::at("the instance's extensions"))?;
            let offers = |name: &CStr| offered.iter().any(|extension| extension.extension_name_as_c_str() == Ok(name));

            let layer_names: Vec<*const c_char> = is_validated.then_some(VALIDATION_LAYER.as_ptr()).into_iter().collect();
            let mut extensions = Vec::new();
            if is_validated {
                extensions.push(ext::debug_utils::NAME.as_ptr());
            }
            // A Mac's Vulkan is a layer over Metal, shown only to who asks for such.
            let portability = offers(khr::portability_enumeration::NAME);
            if portability {
                extensions.push(khr::portability_enumeration::NAME.as_ptr());
            }
            // 1.1 is what Android 10 devices have.
            let application = vk::ApplicationInfo::default().application_name(c"ImmersiveMap").api_version(vk::API_VERSION_1_1);
            let flags = if portability { vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR } else { vk::InstanceCreateFlags::empty() };
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&application).enabled_layer_names(&layer_names).enabled_extension_names(&extensions).flags(flags), None)
                .map_err(VulkanError::at("the instance"))?;

            let complaints = Box::new(AtomicU64::new(0));
            let messenger = is_validated.then(|| {
                let utils = ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                    .pfn_user_callback(Some(validation_message))
                    .user_data(std::ptr::from_ref(&*complaints).cast_mut().cast());
                utils.create_debug_utils_messenger(&info, None).map(|messenger| (utils, messenger))
            });
            let messenger = messenger.and_then(Result::ok);

            match Self::on_instance(&instance) {
                Ok((physical, name, queue_family, raw, allocator)) => {
                    let queue = Mutex::new(raw.get_device_queue(queue_family, 0));
                    Ok(Arc::new(Device { allocator: Some(Mutex::new(allocator)), queue, queue_family, name, is_validated, raw, physical, messenger, complaints, instance, _entry: entry }))
                }
                Err(error) => {
                    if let Some((utils, messenger)) = &messenger {
                        utils.destroy_debug_utils_messenger(*messenger, None);
                    }
                    instance.destroy_instance(None);
                    Err(error)
                }
            }
        }
    }

    unsafe fn on_instance(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, String, u32, ash::Device, Allocator), VulkanError> {
        // Safety: the instance is live, and the device is destroyed here when its allocator cannot be made.
        unsafe {
            let usable = |physical: vk::PhysicalDevice| {
                let properties = instance.get_physical_device_properties(physical);
                let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
                let family = instance.get_physical_device_queue_family_properties(physical).iter().position(|family| family.queue_flags.contains(both))?;
                (properties.api_version >= vk::API_VERSION_1_1).then_some((physical, properties, family as u32))
            };
            let (physical, properties, queue_family) = instance
                .enumerate_physical_devices()
                .map_err(VulkanError::at("the devices"))?
                .into_iter()
                .filter_map(usable)
                .min_by_key(|(_, properties, _)| properties.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU)
                .ok_or_else(|| VulkanError("no device with Vulkan 1.1 that draws and computes".to_owned()))?;
            let name = properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();

            let offered = instance.enumerate_device_extension_properties(physical).map_err(VulkanError::at("the device's extensions"))?;
            // The specification asks for it to be taken where it is offered.
            let subset = offered.iter().any(|extension| extension.extension_name_as_c_str() == Ok(khr::portability_subset::NAME));
            let extensions: Vec<*const c_char> = subset.then_some(khr::portability_subset::NAME.as_ptr()).into_iter().collect();
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&[1.0])];
            let raw = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions), None).map_err(VulkanError::at("the device"))?;
            let allocator = Allocator::new(&AllocatorCreateDesc { instance: instance.clone(), device: raw.clone(), physical_device: physical, debug_settings: Default::default(), buffer_device_address: false, allocation_sizes: Default::default() });
            match allocator {
                Ok(allocator) => Ok((physical, name, queue_family, raw, allocator)),
                Err(error) => {
                    raw.destroy_device(None);
                    Err(VulkanError(format!("the memory: {error}")))
                }
            }
        }
    }

    pub fn raw(&self) -> &ash::Device {
        &self.raw
    }

    pub fn allocator(&self) -> &Mutex<Allocator> {
        self.allocator.as_ref().expect("taken in drop alone")
    }

    pub fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        // Safety: the physical device is the instance's.
        unsafe { self.instance.get_physical_device_memory_properties(self.physical) }
    }

    pub fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        // Safety: as above.
        unsafe { self.instance.get_physical_device_format_properties(self.physical, format) }
    }

    /// How many times the validation layer complained.
    pub fn complaints(&self) -> u64 {
        self.complaints.load(Ordering::Relaxed)
    }

    /// Submits `work`, recorded into a command buffer of its own, and waits for the GPU to finish it.
    pub fn run_and_wait(&self, work: impl FnOnce(vk::CommandBuffer)) -> Result<(), VulkanError> {
        // Safety: the pool and the fence are this call's own, and the GPU is done with them when they go.
        unsafe {
            let pool = self.raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None).map_err(VulkanError::at("a command pool"))?;
            let fence = self.raw.create_fence(&vk::FenceCreateInfo::default(), None);
            let outcome = fence.and_then(|fence| {
                let commands = self.raw.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                self.raw.begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                work(commands);
                self.raw.end_command_buffer(commands)?;
                let buffers = [commands];
                self.raw.queue_submit(*self.queue.lock().expect("the queue"), &[vk::SubmitInfo::default().command_buffers(&buffers)], fence)?;
                self.raw.wait_for_fences(&[fence], true, u64::MAX)
            });
            if outcome.is_err() {
                // Whatever did reach the queue must be done before its pool goes.
                let _ = self.raw.device_wait_idle();
            }
            if let Ok(fence) = fence {
                self.raw.destroy_fence(fence, None);
            }
            self.raw.destroy_command_pool(pool, None);
            outcome.map_err(VulkanError::at("the GPU's work"))
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // Safety: whatever was made of the device held it, so nothing of it is left.
        unsafe {
            let _ = self.raw.device_wait_idle();
            self.allocator = None;
            self.raw.destroy_device(None);
            if let Some((utils, messenger)) = &self.messenger {
                utils.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
