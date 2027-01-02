//! Vulkan compute backend (any GPU with a Vulkan driver: Linux, Windows, Android, MoltenVK): the
//! Vulkan loader is opened at run time with `dlsym`, so the binary has no Vulkan dependency and
//! runs unchanged on machines without it. The shaders are GLSL compute sources in `src/vulkan/`
//! with their compiled SPIR-V checked in next to them and embedded here, so nothing is needed at
//! build time either; `tools/vulkan_shaders.sh` regenerates the SPIR-V (it needs `glslc`).
//!
//! Dense matmuls in both prefill and generation (see `wants`): bf16, Q8, Q4, affine Q4 and GGUF.
//! Sampling stays on the CPU. On discrete GPUs and GB10, eligible dense models also run
//! attention and the intervening kernels in the same decode submission (OXINFER_VULKAN_PLAN=0|1
//! overrides the automatic choice).
//!
//! Only Vulkan 1.0 core features are required (no extension, no 8- or 16-bit storage access:
//! the shaders read the weights as 32-bit words), plus compute workgroups of 256 invocations
//! with 16 KiB of shared memory, which the backend checks when it starts.
//!
//! Memory: nothing assumes unified memory. On discrete (and virtual) devices the weights are
//! copied once into device-local buffers through a host-visible staging buffer, and each batch
//! copies the activations up and the results down inside its submission. On integrated devices
//! the buffers are host-visible and the shaders read and write them directly
//! (`OXINFER_VULKAN_STAGED=0|1` forces either mode). A weight matrix larger than the device's
//! `maxStorageBufferRange` or `maxMemoryAllocationSize` is split by rows into several buffers
//! (one dispatch each), and a batch whose activations exceed them is run in several token
//! ranges. A matrix that does not fit in device memory is declined (that layer stays on the
//! CPU); with `VK_EXT_memory_budget` the heap's budget is checked first, since some drivers
//! overcommit instead of failing.
//!
//! In prefill every output is one accumulator taking one fused multiply-add per input in order, the CPU
//! prefill GEMM's arithmetic; whether the results are bit-identical to the CPU's depends on the
//! driver compiling `fma` to a fused operation (see the README for what was measured).
//! For short batches 32 lanes sum each dot product in parallel, with an f32 tree reduction.
//! `cargo test --lib vulkan::` compares each format with references computed from its
//! definition, in both memory modes; the tests skip on machines without a Vulkan device.

pub(crate) mod decode;
mod moe;

use crate::gpu::{Backend, DeviceWeight, Job, WeightRef};
use anyhow::{Result, anyhow, bail};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const TILE: usize = 64;
/// Use existing CPU workers for staged transfers of at least 2 MiB.
/// Each job copies 256 KiB (including a possible short final job).
const COPY_CHUNK: usize = 64 * 1024;
const COPY_MIN: usize = 8 * COPY_CHUNK;
/// GEMM processes a 64 by 64 tile. For fewer than MIN_T tokens use GEMV
/// (eight output rows and a single token per group), with no token padding.
const MV_ROWS: usize = 8;
const MIN_T: usize = 16;
/// Smallest matmul worth a submission: the CUDA backend's threshold where every batch is copied
/// to the device and back, Metal's where the buffers are shared. Not tuned for Vulkan.
const MIN_FLOPS_STAGED: f64 = 1e9;
const MIN_FLOPS_DIRECT: f64 = 3e8;
/// Device memory left free when the driver reports its budget.
const VRAM_RESERVE: u64 = 512 << 20;
/// Size of the staging buffer weights are uploaded through.
const UPLOAD_STAGE: u64 = 32 << 20;
/// Descriptor sets (one per dispatch of a submission) per pool.
const SETS_PER_POOL: u32 = 64;

// The two kernels for each format are adjacent. A weight upload serves both.
macro_rules! shaders {
    ($($fmt:literal),+) => {
        &[$(include_bytes!(concat!("vulkan/gemm_", $fmt, ".spv")) as &[u8],
            include_bytes!(concat!("vulkan/gemv_", $fmt, ".spv")) as &[u8]),+,include_bytes!("vulkan/decode.spv") as &[u8],
            include_bytes!("vulkan/decode_half.spv") as &[u8], include_bytes!("vulkan/gdn.spv") as &[u8],
            include_bytes!("vulkan/lora.spv") as &[u8]]
    };
}
const STEP_PIPELINE: usize = SPIRV.len() - 4;
const GDN_PIPELINE: usize = STEP_PIPELINE + 2;
const LORA_PIPELINE: usize = STEP_PIPELINE + 3;
const SPIRV: &[&[u8]] = shaders!("bf16", "q8", "q4", "q4a", "gguf", "f16", "iq");

// Dispatchable handles are pointers; the others are 64-bit on every platform.
type Ptr = *mut c_void;
type H = u64;

// Structure types, flags and enums used below (vulkan_core.h).
const ST_APPLICATION_INFO: u32 = 0;
const ST_INSTANCE_CREATE_INFO: u32 = 1;
const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const ST_DEVICE_CREATE_INFO: u32 = 3;
const ST_SUBMIT_INFO: u32 = 4;
const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
const ST_BUFFER_CREATE_INFO: u32 = 12;
const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const ST_MEMORY_BARRIER: u32 = 46;
const ST_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const ST_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: u32 = 1000059006;
const ST_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES: u32 = 1000168000;
const ST_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES: u32 = 1000237000;

const API_1_0: u32 = 1 << 22;
const API_1_1: u32 = (1 << 22) | (1 << 12);
const QUEUE_COMPUTE: u32 = 2;
const MEM_DEVICE_LOCAL: u32 = 1;
const MEM_HOST_VISIBLE: u32 = 2;
const MEM_HOST_COHERENT: u32 = 4;
const MEM_HOST_CACHED: u32 = 8;
const USAGE_TRANSFER_SRC: u32 = 1;
const USAGE_TRANSFER_DST: u32 = 2;
const USAGE_STORAGE: u32 = 32;
const DESCRIPTOR_STORAGE_BUFFER: u32 = 7;
const STAGE_COMPUTE: u32 = 32;
const BIND_POINT_COMPUTE: u32 = 1;
const PIPELINE_STAGE_COMPUTE: u32 = 2048;
const PIPELINE_STAGE_TRANSFER: u32 = 4096;
const PIPELINE_STAGE_HOST: u32 = 16384;
const ACCESS_SHADER_READ: u32 = 32;
const ACCESS_SHADER_WRITE: u32 = 64;
const ACCESS_TRANSFER_READ: u32 = 2048;
const ACCESS_TRANSFER_WRITE: u32 = 4096;
const ACCESS_HOST_READ: u32 = 8192;
const COMMAND_POOL_RESET_COMMAND_BUFFER: u32 = 2;
const COMMAND_BUFFER_ONE_TIME_SUBMIT: u32 = 1;
const DEVICE_TYPE_INTEGRATED: u32 = 1;
const DEVICE_TYPE_DISCRETE: u32 = 2;
const DEVICE_TYPE_CPU: u32 = 4;

#[repr(C)]
pub struct ApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    app_name: *const c_char,
    app_version: u32,
    engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}
#[repr(C)]
pub struct InstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    app_info: *const ApplicationInfo,
    layer_count: u32,
    layers: *const *const c_char,
    ext_count: u32,
    exts: *const *const c_char,
}
#[repr(C)]
pub struct DeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    priorities: *const f32,
}
#[repr(C)]
pub struct DeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_info_count: u32,
    queue_infos: *const DeviceQueueCreateInfo,
    layer_count: u32,
    layers: *const *const c_char,
    ext_count: u32,
    exts: *const *const c_char,
    features: *const c_void,
}
#[repr(C)]
pub struct BufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_count: u32,
    queue_families: *const u32,
}
#[repr(C)]
#[derive(Default)]
pub struct MemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
}
#[repr(C)]
pub struct MemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    size: u64,
    memory_type_index: u32,
}
#[repr(C)]
pub struct ShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    code: *const u32,
}
#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    immutable_samplers: *const c_void,
}
#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    bindings: *const DescriptorSetLayoutBinding,
}
#[repr(C)]
pub struct PushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}
#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    set_layouts: *const H,
    push_constant_range_count: u32,
    push_constant_ranges: *const PushConstantRange,
}
#[repr(C)]
struct SpecializationMapEntry {
    constant_id: u32,
    offset: u32,
    size: usize,
}
#[repr(C)]
struct SpecializationInfo {
    count: u32,
    entries: *const SpecializationMapEntry,
    size: usize,
    data: *const c_void,
}
#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: H,
    name: *const c_char,
    specialization_info: *const c_void,
}
#[repr(C)]
pub struct ComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: PipelineShaderStageCreateInfo,
    layout: H,
    base_pipeline: H,
    base_pipeline_index: i32,
}
#[repr(C)]
pub struct DescriptorPoolSize {
    ty: u32,
    count: u32,
}
#[repr(C)]
pub struct DescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    pool_sizes: *const DescriptorPoolSize,
}
#[repr(C)]
pub struct DescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    pool: H,
    count: u32,
    set_layouts: *const H,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorBufferInfo {
    buffer: H,
    offset: u64,
    range: u64,
}
#[repr(C)]
pub struct WriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: H,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    image_info: *const c_void,
    buffer_info: *const DescriptorBufferInfo,
    texel_buffer_view: *const c_void,
}
#[repr(C)]
pub struct CommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}
#[repr(C)]
pub struct CommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    pool: H,
    level: u32,
    count: u32,
}
#[repr(C)]
pub struct CommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    inheritance: *const c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BufferCopy {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}
#[repr(C)]
pub struct SubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    wait_semaphores: *const H,
    wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    command_buffers: *const Ptr,
    signal_semaphore_count: u32,
    signal_semaphores: *const H,
}
#[repr(C)]
pub struct MemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access: u32,
    dst_access: u32,
}
/// The gemm shaders' push constants (`src/vulkan/gemm.comp`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Push {
    n_out: u32,
    n_in: u32,
    row0: u32,
    s_base: u32,
    o_base: u32,
    gpr: u32,
    gk: u32,
}

// The loader exports every core command, so they are resolved by name like any C library's.
// (`extern "C"`: VKAPI_CALL is the C convention on every 64-bit target and on 32-bit ARM.)
dlsym::library! {
    pub struct Vk {
        unsafe extern "C" {
            #[optional]
            pub fn vkEnumerateInstanceVersion(v: *mut u32) -> c_int;
            pub fn vkCreateInstance(info: *const InstanceCreateInfo, alloc: *const c_void, out: *mut Ptr) -> c_int;
            pub fn vkDestroyInstance(inst: Ptr, alloc: *const c_void);
            pub fn vkEnumeratePhysicalDevices(inst: Ptr, count: *mut u32, devs: *mut Ptr) -> c_int;
            pub fn vkGetPhysicalDeviceProperties(pd: Ptr, props: *mut u8);
            #[optional]
            pub fn vkGetPhysicalDeviceProperties2(pd: Ptr, props: *mut u8);
            pub fn vkGetPhysicalDeviceMemoryProperties(pd: Ptr, props: *mut u8);
            #[optional]
            pub fn vkGetPhysicalDeviceMemoryProperties2(pd: Ptr, props: *mut u8);
            pub fn vkGetPhysicalDeviceQueueFamilyProperties(pd: Ptr, count: *mut u32, props: *mut u8);
            pub fn vkEnumerateDeviceExtensionProperties(pd: Ptr, layer: *const c_char, count: *mut u32, props: *mut u8) -> c_int;
            pub fn vkCreateDevice(pd: Ptr, info: *const DeviceCreateInfo, alloc: *const c_void, out: *mut Ptr) -> c_int;
            pub fn vkDestroyDevice(dev: Ptr, alloc: *const c_void);
            pub fn vkGetDeviceQueue(dev: Ptr, family: u32, index: u32, out: *mut Ptr);
            pub fn vkDeviceWaitIdle(dev: Ptr) -> c_int;
            pub fn vkCreateBuffer(dev: Ptr, info: *const BufferCreateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkDestroyBuffer(dev: Ptr, buf: H, alloc: *const c_void);
            pub fn vkGetBufferMemoryRequirements(dev: Ptr, buf: H, out: *mut MemoryRequirements);
            pub fn vkAllocateMemory(dev: Ptr, info: *const MemoryAllocateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkFreeMemory(dev: Ptr, mem: H, alloc: *const c_void);
            pub fn vkBindBufferMemory(dev: Ptr, buf: H, mem: H, offset: u64) -> c_int;
            pub fn vkMapMemory(dev: Ptr, mem: H, offset: u64, size: u64, flags: u32, out: *mut *mut c_void) -> c_int;
            pub fn vkUnmapMemory(dev: Ptr, mem: H);
            pub fn vkCreateShaderModule(dev: Ptr, info: *const ShaderModuleCreateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkDestroyShaderModule(dev: Ptr, module: H, alloc: *const c_void);
            pub fn vkCreateDescriptorSetLayout(dev: Ptr, info: *const DescriptorSetLayoutCreateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkDestroyDescriptorSetLayout(dev: Ptr, layout: H, alloc: *const c_void);
            pub fn vkCreatePipelineLayout(dev: Ptr, info: *const PipelineLayoutCreateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkDestroyPipelineLayout(dev: Ptr, layout: H, alloc: *const c_void);
            pub fn vkCreateComputePipelines(
                dev: Ptr, cache: H, count: u32, infos: *const ComputePipelineCreateInfo, alloc: *const c_void, out: *mut H,
            ) -> c_int;
            pub fn vkDestroyPipeline(dev: Ptr, pipeline: H, alloc: *const c_void);
            pub fn vkCreateDescriptorPool(dev: Ptr, info: *const DescriptorPoolCreateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkDestroyDescriptorPool(dev: Ptr, pool: H, alloc: *const c_void);
            pub fn vkAllocateDescriptorSets(dev: Ptr, info: *const DescriptorSetAllocateInfo, out: *mut H) -> c_int;
            pub fn vkUpdateDescriptorSets(dev: Ptr, n_writes: u32, writes: *const WriteDescriptorSet, n_copies: u32, copies: *const c_void);
            pub fn vkCreateCommandPool(dev: Ptr, info: *const CommandPoolCreateInfo, alloc: *const c_void, out: *mut H) -> c_int;
            pub fn vkDestroyCommandPool(dev: Ptr, pool: H, alloc: *const c_void);
            pub fn vkAllocateCommandBuffers(dev: Ptr, info: *const CommandBufferAllocateInfo, out: *mut Ptr) -> c_int;
            pub fn vkBeginCommandBuffer(cmd: Ptr, info: *const CommandBufferBeginInfo) -> c_int;
            pub fn vkEndCommandBuffer(cmd: Ptr) -> c_int;
            pub fn vkCmdBindPipeline(cmd: Ptr, bind_point: u32, pipeline: H);
            pub fn vkCmdBindDescriptorSets(
                cmd: Ptr, bind_point: u32, layout: H, first: u32, count: u32, sets: *const H, n_dynamic: u32, dynamic: *const u32,
            );
            pub fn vkCmdPushConstants(cmd: Ptr, layout: H, stages: u32, offset: u32, size: u32, values: *const c_void);
            pub fn vkCmdDispatch(cmd: Ptr, x: u32, y: u32, z: u32);
            pub fn vkCmdCopyBuffer(cmd: Ptr, src: H, dst: H, count: u32, regions: *const BufferCopy);
            pub fn vkCmdPipelineBarrier(
                cmd: Ptr, src_stages: u32, dst_stages: u32, dependency_flags: u32,
                n_memory: u32, memory: *const MemoryBarrier,
                n_buffer: u32, buffer: *const c_void, n_image: u32, image: *const c_void,
            );
            pub fn vkQueueSubmit(queue: Ptr, count: u32, submits: *const SubmitInfo, fence: H) -> c_int;
            pub fn vkQueueWaitIdle(queue: Ptr) -> c_int;
        }
    }
}

fn check(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let text = match rc {
        -1 => "out of host memory",
        -2 => "out of device memory",
        -3 => "initialization failed",
        -4 => "device lost",
        -7 => "extension not present",
        -8 => "feature not present",
        -9 => "incompatible driver",
        _ => bail!("{what}: error {rc}"),
    };
    Err(anyhow!("{what}: {text}"))
}

fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_ne_bytes(b[at..at + 4].try_into().unwrap())
}

/// A buffer with its own memory; `ptr` is the mapping when it is mapped.
struct Buf {
    buffer: H,
    memory: H,
    memory_type: u32,
    size: u64,
    ptr: *mut u8,
}

impl Default for Buf {
    fn default() -> Self {
        Buf {
            buffer: 0,
            memory: 0,
            memory_type: 0,
            size: 0,
            ptr: std::ptr::null_mut(),
        }
    }
}

/// Where a buffer's memory should live, in order of preference (see [`Core::pick_type`]).
#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// Device memory the host need not see (weights and activations of a discrete device).
    Device,
    /// Host-visible memory for transfers or small activations.
    Host,
    /// Host-visible memory the shaders work in (integrated devices): device-local if possible.
    Shared,
}

// One allocation from a device heap.
struct Allocation {
    core: Arc<Core>,
    buf: Buf,
}
// GPU access is serialized under VulkanBackend::st. Host writes finish before
// sharing an allocation. A completed submission's mapped data may be read
// while holding the queue lock or owning the buffer or session exclusively.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        self.core.destroy_buf(&mut self.buf);
    }
}

impl Allocation {
    fn write_prompt(&mut self, x: &[f32]) {
        assert!(!self.buf.ptr.is_null() && std::mem::size_of_val(x) as u64 <= self.buf.size);
        // Capture the allocation as a whole, keeping its mapping alive.
        let mapped = |a: &Allocation| a.buf.ptr.cast::<f32>();
        crate::pool::run(x.len().div_ceil(COPY_CHUNK), &|i| {
            let start = i * COPY_CHUNK;
            let count = COPY_CHUNK.min(x.len() - start);
            // SAFETY: workers write disjoint ranges in the exclusively
            // borrowed mapped buffer. All finish before queue submission.
            unsafe { std::ptr::copy_nonoverlapping(x.as_ptr().add(start), mapped(self).add(start), count) };
        });
    }
}

/// The instance and device, shared with the weights (which free their buffers on drop).
struct Core {
    vk: Vk,
    inst: Ptr,
    pd: Ptr,
    dev: Ptr,
    queue: Ptr,
    /// (property flags, heap) of each memory type.
    mem_types: Vec<(u32, u32)>,
    /// VK_EXT_memory_budget is enabled.
    budget: bool,
    allocs: AtomicU32,
    max_allocs: u32,
}
unsafe impl Send for Core {}
unsafe impl Sync for Core {}

impl Drop for Core {
    fn drop(&mut self) {
        unsafe {
            if !self.dev.is_null() {
                self.vk.vkDeviceWaitIdle(self.dev);
            }
            let _one = crate::platform::gpu::vulkan::lifecycle();
            if !self.dev.is_null() {
                self.vk.vkDestroyDevice(self.dev, std::ptr::null());
            }
            self.vk.vkDestroyInstance(self.inst, std::ptr::null());
        }
    }
}

impl Core {
    /// The first memory type among `bits` (a buffer's `memoryTypeBits`) with the properties of
    /// the earliest possible preference of `place`.
    fn pick_type(&self, bits: u32, place: Place) -> Option<u32> {
        const HOST: u32 = MEM_HOST_VISIBLE | MEM_HOST_COHERENT;
        // (required, excluded)
        let prefs: &[(u32, u32)] = match place {
            Place::Device => &[(MEM_DEVICE_LOCAL, MEM_HOST_VISIBLE), (MEM_DEVICE_LOCAL, 0), (0, 0)],
            // Cached memory first: results are read back from it.
            Place::Host => &[(HOST | MEM_HOST_CACHED, 0), (HOST, 0)],
            Place::Shared => &[
                (HOST | MEM_HOST_CACHED | MEM_DEVICE_LOCAL, 0),
                (HOST | MEM_HOST_CACHED, 0),
                (HOST | MEM_DEVICE_LOCAL, 0),
                (HOST, 0),
            ],
        };
        for &(want, avoid) in prefs {
            for (i, &(flags, _)) in self.mem_types.iter().enumerate() {
                if bits & (1 << i) != 0 && flags & want == want && flags & avoid == 0 {
                    return Some(i as u32);
                }
            }
        }
        None
    }

    /// Bytes the heap of memory type `ty` can still take within its budget, when the driver
    /// reports budgets.
    fn heap_room(&self, ty: u32) -> Option<u64> {
        if !self.budget {
            return None;
        }
        // VkPhysicalDeviceMemoryProperties2 (536 bytes) chained to
        // VkPhysicalDeviceMemoryBudgetPropertiesEXT (272: heapBudget[16] @16, heapUsage[16] @144).
        let mut budget = [0u64; 34];
        let mut props = [0u64; 67];
        budget[0] = ST_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES as u64;
        props[0] = ST_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 as u64;
        props[1] = budget.as_mut_ptr() as u64;
        unsafe { self.vk.vkGetPhysicalDeviceMemoryProperties2(self.pd, props.as_mut_ptr() as *mut u8) }?;
        let heap = self.mem_types[ty as usize].1 as usize;
        let (b, used) = (budget[2 + heap], budget[18 + heap]);
        (b > 0).then(|| b.saturating_sub(used))
    }

    /// A buffer of `size` bytes with its own memory, mapped if `map`. `reserve`: bytes its heap
    /// must keep free after the allocation where the driver reports budgets. None when the
    /// device has no room (or no suitable memory).
    fn create_buf(&self, size: u64, usage: u32, place: Place, map: bool, reserve: Option<u64>) -> Option<Buf> {
        if self.allocs.load(Ordering::Relaxed) >= self.max_allocs {
            return None;
        }
        let info = BufferCreateInfo {
            s_type: ST_BUFFER_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            size,
            usage,
            sharing_mode: 0,
            queue_family_count: 0,
            queue_families: std::ptr::null(),
        };
        let mut b = Buf { size, ..Buf::default() };
        if unsafe { self.vk.vkCreateBuffer(self.dev, &info, std::ptr::null(), &mut b.buffer) } != 0 {
            return None;
        }
        let mut req = MemoryRequirements::default();
        unsafe { self.vk.vkGetBufferMemoryRequirements(self.dev, b.buffer, &mut req) };
        let ok = (|| {
            let ty = self.pick_type(req.memory_type_bits, place)?;
            b.memory_type = ty;
            if let (Some(reserve), Some(room)) = (reserve, self.heap_room(ty))
                && room < req.size.saturating_add(reserve)
            {
                return None;
            }
            let alloc = MemoryAllocateInfo {
                s_type: ST_MEMORY_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                size: req.size,
                memory_type_index: ty,
            };
            if unsafe { self.vk.vkAllocateMemory(self.dev, &alloc, std::ptr::null(), &mut b.memory) } != 0 {
                b.memory = 0;
                return None;
            }
            self.allocs.fetch_add(1, Ordering::Relaxed);
            if unsafe { self.vk.vkBindBufferMemory(self.dev, b.buffer, b.memory, 0) } != 0 {
                return None;
            }
            if map {
                let mut p = std::ptr::null_mut();
                if unsafe { self.vk.vkMapMemory(self.dev, b.memory, 0, !0, 0, &mut p) } != 0 || p.is_null() {
                    return None;
                }
                b.ptr = p as *mut u8;
            }
            Some(())
        })();
        if ok.is_none() {
            self.destroy_buf(&mut b);
            return None;
        }
        Some(b)
    }

    /// Frees a buffer and its memory (unmapping it); the buffer must not be in use by a pending
    /// submission.
    fn destroy_buf(&self, b: &mut Buf) {
        unsafe {
            if b.buffer != 0 {
                self.vk.vkDestroyBuffer(self.dev, b.buffer, std::ptr::null());
            }
            if b.memory != 0 {
                self.vk.vkFreeMemory(self.dev, b.memory, std::ptr::null());
                self.allocs.fetch_sub(1, Ordering::Relaxed);
            }
        }
        *b = Buf::default();
    }
}

/// Whole rows `row0 .. row0 + rows` of a weight matrix in one buffer: the values, the scales
/// from byte `s_off` and the affine offsets from byte `o_off`.
struct Chunk {
    buf: Buf,
    row0: usize,
    rows: usize,
    s_off: u64,
    o_off: u64,
}

/// A weight matrix on the device, freed when its layer is dropped.
struct VkWeight {
    core: Arc<Core>,
    /// Index of the format's pipeline.
    fmt: usize,
    n_out: usize,
    n_in: usize,
    gpr: u32,
    gk: u32,
    chunks: Vec<Chunk>,
}
unsafe impl Send for VkWeight {}
unsafe impl Sync for VkWeight {}

impl Drop for VkWeight {
    fn drop(&mut self) {
        // Submissions are synchronous and borrow the weight, so none is pending.
        for c in &mut self.chunks {
            self.core.destroy_buf(&mut c.buf);
        }
    }
}

/// What a submission needs exclusively: the command buffer, the descriptor sets, the staging
/// buffers.
struct State {
    cmd: Ptr,
    pools: Vec<H>,
    sets: Vec<H>,
    /// Identity of the decoder session whose buffers are in these sets.
    /// An opaque marker never retains the plan or its device allocations.
    decode_bindings: Option<Arc<()>>,
    /// Activations and results in host-visible memory (mapped), and on the device when staged.
    xh: Buf,
    yh: Buf,
    xd: Buf,
    yd: Buf,
    /// Weights on their way to device-local buffers (mapped).
    up: Buf,
}

#[derive(Default)]
struct Stats {
    calls: AtomicU64,
    gemv: AtomicU64,
    steps: AtomicU64,
    routed: AtomicU64,
    bindings: AtomicU64,
    copy_in_ns: AtomicU64,
    gpu_ns: AtomicU64,
    copy_out_ns: AtomicU64,
}

/// Each packed IQ chunk carries a copy of its small lookup table, so both
/// kernels can read it through the weight binding, even in whole-step plans.
fn iq_grid(kind: crate::ggml::GgmlType) -> &'static [u8] {
    use crate::ggml::{GgmlType::*, tables::*};
    fn bytes<T>(values: &'static [T]) -> &'static [u8] {
        // SAFETY: only fully initialized u32 and u64 grid entries are used here.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
    }
    match kind {
        IQ1_S | IQ1_M => bytes(&IQ1S_GRID),
        IQ2_XXS => bytes(&IQ2XXS_GRID),
        IQ2_XS => bytes(&IQ2XS_GRID),
        IQ2_S => bytes(&IQ2S_GRID),
        IQ3_XXS => bytes(&IQ3XXS_GRID),
        IQ3_S => bytes(&IQ3S_GRID),
        _ => &[],
    }
}

pub struct VulkanBackend {
    core: Arc<Core>,
    st: Mutex<State>,
    /// At most one prompt pass borrows staging buffers outside the queue.
    /// Concurrent passes can still submit with the regular serial copies.
    parallel_copy: Mutex<()>,
    set_layout: H,
    layout: H,
    modules: [H; SPIRV.len()],
    /// bf16, q8, q4, affine q4, GGUF, f16, GGUF IQ1–3.
    pipelines: [H; SPIRV.len()],
    /// Compiled lazily for a GGUF type and operation (matrix or vector). A device
    /// can decline a specialization and keep using the general shader for it.
    specialized: [[OnceLock<Option<H>>; 2]; crate::ggml::GgmlType::MXFP4 as usize + 1],
    specialize: bool,
    routed: moe::Pipelines,
    experts: bool,
    decode_experts: bool,
    cmd_pool: H,
    /// Weights in device-local memory behind a staging buffer, activations copied up and down
    /// per batch; otherwise everything in host-visible memory the shaders use directly.
    staged: bool,
    /// Minimum elements for a resident short-row product. Integrated devices share
    /// bandwidth with a CPU that may already be competitive on quantized weights.
    min_gemv: usize,
    whole_steps: bool,
    /// Largest storage-buffer binding and largest allocation, in bytes.
    range_limit: u64,
    alloc_limit: u64,
    /// Workgroups per dispatch along x (rows) and y (tokens).
    max_groups: [u32; 2],
    stats: Stats,
    name: String,
}
unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        let c = &self.core;
        let st = self.st.get_mut().unwrap_or_else(|e| e.into_inner());
        unsafe {
            c.vk.vkQueueWaitIdle(c.queue);
            for b in [&mut st.xh, &mut st.yh, &mut st.xd, &mut st.yd, &mut st.up] {
                c.destroy_buf(b);
            }
            for &p in &st.pools {
                c.vk.vkDestroyDescriptorPool(c.dev, p, std::ptr::null());
            }
            for &p in self.specialized.iter().flatten().filter_map(|p| p.get().and_then(Option::as_ref)) {
                c.vk.vkDestroyPipeline(c.dev, p, std::ptr::null());
            }
            for p in self.routed.handles() {
                c.vk.vkDestroyPipeline(c.dev, p, std::ptr::null());
            }
            for &p in &self.pipelines {
                c.vk.vkDestroyPipeline(c.dev, p, std::ptr::null());
            }
            for &m in &self.modules {
                c.vk.vkDestroyShaderModule(c.dev, m, std::ptr::null());
            }
            c.vk.vkDestroyPipelineLayout(c.dev, self.layout, std::ptr::null());
            c.vk.vkDestroyDescriptorSetLayout(c.dev, self.set_layout, std::ptr::null());
            // Frees the command buffer with it.
            c.vk.vkDestroyCommandPool(c.dev, self.cmd_pool, std::ptr::null());
        }
    }
}

fn choose_steps(kind: u32, name: &str, mode: Option<&str>, limit: Option<usize>) -> bool {
    crate::gpu::vulkan_plan(kind == DEVICE_TYPE_DISCRETE, kind == DEVICE_TYPE_INTEGRATED, name, mode, limit)
}

fn expert_policy(kind: u32, name: &str, mode: Option<&str>, limit: Option<usize>) -> (bool, bool) {
    if mode == Some("prompt") {
        return (true, false);
    }
    // GB10 uses one memory pool. Its CPU can read a few selected experts
    // faster than submitting a whole layer, especially with Q4_K. The
    // upload pays off over several prompts on a reusable backend.
    if kind == DEVICE_TYPE_INTEGRATED && name == "NVIDIA GB10" && mode != Some("1") {
        return (limit.is_none() && mode != Some("0"), false);
    }
    let enabled = choose_steps(kind, name, mode, limit);
    (enabled, enabled)
}

/// A driver that declines a decode shader can still run the matrix kernels.
/// Gated DeltaNet and LoRA are independent optional shaders.
fn init_pipelines(steps: bool, mut create: impl FnMut(usize) -> Result<()>, mut warn: impl FnMut(String)) -> Result<bool> {
    for i in 0..STEP_PIPELINE {
        create(i)?;
    }
    if steps {
        for i in STEP_PIPELINE..SPIRV.len() {
            if let Err(e) = create(i) {
                let feature = match i {
                    GDN_PIPELINE => "Gated DeltaNet steps",
                    LORA_PIPELINE => "LoRA steps",
                    _ => "whole decode steps",
                };
                warn(format!(
                    "Vulkan {feature} unavailable ({e}), using individual matrix kernels where needed"
                ));
                if i < GDN_PIPELINE {
                    return Ok(false);
                }
            }
        }
    }
    Ok(steps)
}

impl VulkanBackend {
    /// The backend on physical device `index` (the loader's enumeration order, as in
    /// [`crate::platform::GpuInfo::index`]).
    pub fn new(index: usize) -> Result<Self> {
        Self::new_for_reply(index, None)
    }

    pub(crate) fn new_for_reply(index: usize, limit: Option<usize>) -> Result<Self> {
        let staged = match std::env::var("OXINFER_VULKAN_STAGED").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        };
        Self::with_mode(index, staged, limit)
    }

    /// [`Self::new`] with the memory mode forced (`staged`), or chosen from the device type.
    fn with_mode(index: usize, staged: Option<bool>, limit: Option<usize>) -> Result<Self> {
        let vk = {
            use dlsym::Bindings;
            // SAFETY: the loader's initialisers have no preconditions.
            unsafe { Vk::open_first(crate::platform::gpu::vulkan::CANDIDATES.iter().copied()) }.map_err(|e| anyhow!("libvulkan: {e}"))?
        };
        // A 1.1 instance where the loader has one (for the properties2 queries below).
        let mut inst_ver = API_1_0;
        if unsafe { vk.vkEnumerateInstanceVersion(&mut inst_ver) } != Some(0) {
            inst_ver = API_1_0;
        }
        let v11 = inst_ver >= API_1_1;
        let app = ApplicationInfo {
            s_type: ST_APPLICATION_INFO,
            p_next: std::ptr::null(),
            app_name: c"oxinfer".as_ptr(),
            app_version: 0,
            engine_name: c"oxinfer".as_ptr(),
            engine_version: 0,
            api_version: if v11 { API_1_1 } else { API_1_0 },
        };
        let info = InstanceCreateInfo {
            s_type: ST_INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            app_info: &app,
            layer_count: 0,
            layers: std::ptr::null(),
            ext_count: 0,
            exts: std::ptr::null(),
        };
        let mut inst: Ptr = std::ptr::null_mut();
        // One at a time in the process (see `lifecycle`); `core` below takes it again when it
        // is dropped, so it is never held across a return.
        let one = crate::platform::gpu::vulkan::lifecycle();
        let rc = unsafe { vk.vkCreateInstance(&info, std::ptr::null(), &mut inst) };
        drop(one);
        check(rc, "vkCreateInstance")?;
        // From here on `core` owns the instance (and the device once it exists).
        let mut core = Core {
            vk,
            inst,
            pd: std::ptr::null_mut(),
            dev: std::ptr::null_mut(),
            queue: std::ptr::null_mut(),
            mem_types: Vec::new(),
            budget: false,
            allocs: AtomicU32::new(0),
            max_allocs: 0,
        };
        let vk = &core.vk;

        let mut count = 0u32;
        check(
            unsafe { vk.vkEnumeratePhysicalDevices(inst, &mut count, std::ptr::null_mut()) },
            "vkEnumeratePhysicalDevices",
        )?;
        let mut pds = vec![std::ptr::null_mut(); count as usize];
        let rc = unsafe { vk.vkEnumeratePhysicalDevices(inst, &mut count, pds.as_mut_ptr()) };
        if rc < 0 {
            check(rc, "vkEnumeratePhysicalDevices")?;
        }
        let Some(&pd) = pds.get(index).filter(|_| index < count as usize) else {
            bail!("no physical device #{index} ({count} found)");
        };

        // VkPhysicalDeviceProperties (824 bytes): apiVersion @0, deviceType @16, deviceName @20,
        // limits @296.
        let mut props = vec![0u8; 1024];
        unsafe { vk.vkGetPhysicalDeviceProperties(pd, props.as_mut_ptr()) };
        let dev_api = rd32(&props, 0);
        let dev_type = rd32(&props, 16);
        let dev_name = CStr::from_bytes_until_nul(&props[20..276]).map_or(String::new(), |s| s.to_string_lossy().into_owned());
        const LIMITS: usize = 296;
        let max_range = rd32(&props, LIMITS + 28) as u64; // maxStorageBufferRange
        let max_push = rd32(&props, LIMITS + 32); // maxPushConstantsSize
        let max_allocs = rd32(&props, LIMITS + 36); // maxMemoryAllocationCount
        let max_storage = rd32(&props, LIMITS + 76); // maxPerStageDescriptorStorageBuffers
        let shared_mem = rd32(&props, LIMITS + 216); // maxComputeSharedMemorySize
        let max_groups = [rd32(&props, LIMITS + 220), rd32(&props, LIMITS + 224)]; // maxComputeWorkGroupCount
        let max_invocations = rd32(&props, LIMITS + 232); // maxComputeWorkGroupInvocations
        let max_local_x = rd32(&props, LIMITS + 236); // maxComputeWorkGroupSize[0]
        if max_invocations < 256 || max_local_x < 256 || shared_mem < 2 * 32 * 64 * 4 {
            bail!(
                "{dev_name}: compute limits too small for the GEMM kernel \
                 (workgroup of {max_invocations} invocations, {shared_mem} bytes shared; 256 and 16384 needed)"
            );
        }
        if (max_push as usize) < std::mem::size_of::<decode::Params>() || max_storage < 3 {
            bail!("{dev_name}: push constant or storage buffer limits below the Vulkan minimum");
        }
        // maxMemoryAllocationSize is a 1.1 property; the specification's floor (1 GiB) otherwise.
        let mut alloc_limit = 1u64 << 30;
        if v11 && dev_api >= API_1_1 {
            // VkPhysicalDeviceProperties2 (840 bytes) chained to
            // VkPhysicalDeviceMaintenance3Properties (32: maxMemoryAllocationSize @24).
            let mut m3 = [0u64; 4];
            let mut p2 = [0u64; 105];
            m3[0] = ST_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES as u64;
            p2[0] = ST_PHYSICAL_DEVICE_PROPERTIES_2 as u64;
            p2[1] = m3.as_mut_ptr() as u64;
            if unsafe { vk.vkGetPhysicalDeviceProperties2(pd, p2.as_mut_ptr() as *mut u8) }.is_some() && m3[3] > 0 {
                alloc_limit = m3[3];
            }
        }

        // VkPhysicalDeviceMemoryProperties: memoryTypeCount @0, memoryTypes[32] (flags, heap) @4.
        let mut mp = vec![0u8; 1024];
        unsafe { vk.vkGetPhysicalDeviceMemoryProperties(pd, mp.as_mut_ptr()) };
        let n_types = (rd32(&mp, 0) as usize).min(32);
        let mem_types: Vec<(u32, u32)> = (0..n_types).map(|i| (rd32(&mp, 4 + 8 * i), rd32(&mp, 8 + 8 * i))).collect();

        // The first queue family that does compute (VkQueueFamilyProperties: 24 bytes, flags @0).
        let mut n_fam = 0u32;
        unsafe { vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &mut n_fam, std::ptr::null_mut()) };
        let mut fams = vec![0u8; 24 * n_fam as usize];
        unsafe { vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &mut n_fam, fams.as_mut_ptr()) };
        let family = (0..n_fam as usize)
            .find(|&i| rd32(&fams, 24 * i) & QUEUE_COMPUTE != 0 && rd32(&fams, 24 * i + 4) > 0)
            .ok_or_else(|| anyhow!("{dev_name}: no compute queue"))? as u32;

        // VK_EXT_memory_budget where the device has it (VkExtensionProperties: 260 bytes, the
        // name first). It builds on the 1.1 properties2 query.
        let mut budget = false;
        if v11 && dev_api >= API_1_1 {
            let mut n_ext = 0u32;
            if unsafe { vk.vkEnumerateDeviceExtensionProperties(pd, std::ptr::null(), &mut n_ext, std::ptr::null_mut()) } == 0 {
                let mut exts = vec![0u8; 260 * n_ext as usize];
                let rc = unsafe { vk.vkEnumerateDeviceExtensionProperties(pd, std::ptr::null(), &mut n_ext, exts.as_mut_ptr()) };
                if rc >= 0 {
                    budget = exts
                        .chunks(260)
                        .take(n_ext as usize)
                        .any(|e| CStr::from_bytes_until_nul(e).is_ok_and(|s| s == c"VK_EXT_memory_budget"));
                }
            }
        }

        let priority = 1f32;
        let qinfo = DeviceQueueCreateInfo {
            s_type: ST_DEVICE_QUEUE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_family_index: family,
            queue_count: 1,
            priorities: &priority,
        };
        let ext_names = [c"VK_EXT_memory_budget".as_ptr()];
        let dinfo = DeviceCreateInfo {
            s_type: ST_DEVICE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_info_count: 1,
            queue_infos: &qinfo,
            layer_count: 0,
            layers: std::ptr::null(),
            ext_count: budget as u32,
            exts: if budget { ext_names.as_ptr() } else { std::ptr::null() },
            features: std::ptr::null(),
        };
        let mut dev: Ptr = std::ptr::null_mut();
        let one = crate::platform::gpu::vulkan::lifecycle();
        let rc = unsafe { vk.vkCreateDevice(pd, &dinfo, std::ptr::null(), &mut dev) };
        drop(one);
        check(rc, "vkCreateDevice")?;
        let mut queue: Ptr = std::ptr::null_mut();
        unsafe { vk.vkGetDeviceQueue(dev, family, 0, &mut queue) };
        core.pd = pd;
        core.dev = dev;
        core.queue = queue;
        core.mem_types = mem_types;
        core.budget = budget;
        // Leave some of the allocation count to whatever else the process does with the device.
        core.max_allocs = max_allocs.saturating_sub(64);
        let core = Arc::new(core);
        let vk = &core.vk;

        // One layout for the four kernels: weights, x, y.
        let bindings: Vec<DescriptorSetLayoutBinding> = (0..3)
            .map(|binding| DescriptorSetLayoutBinding {
                binding,
                descriptor_type: DESCRIPTOR_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: STAGE_COMPUTE,
                immutable_samplers: std::ptr::null(),
            })
            .collect();
        let linfo = DescriptorSetLayoutCreateInfo {
            s_type: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            bindings: bindings.as_ptr(),
        };
        let (experts, decode_experts) = expert_policy(dev_type, &dev_name, std::env::var("OXINFER_VULKAN_MOE").ok().as_deref(), limit);
        // Built up field by field so that a failure half-way frees what exists (Drop).
        let mut be = VulkanBackend {
            core: core.clone(),
            parallel_copy: Mutex::new(()),
            st: Mutex::new(State {
                cmd: std::ptr::null_mut(),
                pools: Vec::new(),
                sets: Vec::new(),
                decode_bindings: None,
                xh: Buf::default(),
                yh: Buf::default(),
                xd: Buf::default(),
                yd: Buf::default(),
                up: Buf::default(),
            }),
            set_layout: 0,
            layout: 0,
            modules: [0; SPIRV.len()],
            pipelines: [0; SPIRV.len()],
            specialized: std::array::from_fn(|_| Default::default()),
            // The same startup tradeoff as a whole-step plan, with a separate override.
            specialize: choose_steps(
                dev_type,
                &dev_name,
                std::env::var("OXINFER_VULKAN_SPECIALIZE").ok().as_deref(),
                limit,
            ),
            routed: Default::default(),
            experts,
            decode_experts,
            cmd_pool: 0,
            staged: staged.unwrap_or(dev_type != DEVICE_TYPE_INTEGRATED && dev_type != DEVICE_TYPE_CPU),
            whole_steps: (limit.is_none() || crate::gpu::decode_enabled())
                && choose_steps(dev_type, &dev_name, std::env::var("OXINFER_VULKAN_PLAN").ok().as_deref(), limit),
            min_gemv: std::env::var("OXINFER_VULKAN_GEMV_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if dev_type == DEVICE_TYPE_INTEGRATED || dev_type == DEVICE_TYPE_CPU {
                    32 << 20
                } else {
                    512 << 10
                }),
            range_limit: max_range,
            alloc_limit,
            max_groups,
            stats: Stats::default(),
            name: format!("vulkan ({dev_name})"),
        };
        check(
            unsafe { vk.vkCreateDescriptorSetLayout(dev, &linfo, std::ptr::null(), &mut be.set_layout) },
            "vkCreateDescriptorSetLayout",
        )?;
        let push = PushConstantRange {
            stage_flags: STAGE_COMPUTE,
            offset: 0,
            size: std::mem::size_of::<decode::Params>() as u32,
        };
        let pinfo = PipelineLayoutCreateInfo {
            s_type: ST_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            set_layout_count: 1,
            set_layouts: &be.set_layout,
            push_constant_range_count: 1,
            push_constant_ranges: &push,
        };
        check(
            unsafe { vk.vkCreatePipelineLayout(dev, &pinfo, std::ptr::null(), &mut be.layout) },
            "vkCreatePipelineLayout",
        )?;
        // Unit tests also exercise the plan builder directly on software devices.
        let available = init_pipelines(be.whole_steps || cfg!(test), |i| be.create_pipeline(i), crate::gpu::warn)?;
        be.whole_steps &= available;
        let cpinfo = CommandPoolCreateInfo {
            s_type: ST_COMMAND_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: COMMAND_POOL_RESET_COMMAND_BUFFER,
            queue_family_index: family,
        };
        check(
            unsafe { vk.vkCreateCommandPool(dev, &cpinfo, std::ptr::null(), &mut be.cmd_pool) },
            "vkCreateCommandPool",
        )?;
        let cbinfo = CommandBufferAllocateInfo {
            s_type: ST_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            pool: be.cmd_pool,
            level: 0,
            count: 1,
        };
        let mut cmd: Ptr = std::ptr::null_mut();
        check(
            unsafe { vk.vkAllocateCommandBuffers(dev, &cbinfo, &mut cmd) },
            "vkAllocateCommandBuffers",
        )?;
        be.st.get_mut().unwrap().cmd = cmd;
        Ok(be)
    }

    fn shader_module(&self, bytes: &[u8]) -> Result<H> {
        let (vk, dev) = (&self.core.vk, self.core.dev);
        // Only retain valid handles for Drop if a driver fails during creation.
        let mut module = 0;
        // SPIR-V is a stream of little-endian words.
        let code: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let minfo = ShaderModuleCreateInfo {
            s_type: ST_SHADER_MODULE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            code_size: code.len() * 4,
            code: code.as_ptr(),
        };
        check(
            unsafe { vk.vkCreateShaderModule(dev, &minfo, std::ptr::null(), &mut module) },
            "vkCreateShaderModule",
        )?;
        Ok(module)
    }

    fn create_pipeline(&mut self, i: usize) -> Result<()> {
        let module = self.shader_module(SPIRV[i])?;
        self.modules[i] = module;
        self.pipelines[i] = self.compile(module, None)?;
        Ok(())
    }

    fn compile(&self, module: H, kind: Option<u32>) -> Result<H> {
        let (vk, dev) = (&self.core.vk, self.core.dev);
        let mut pipeline = 0;
        // Vulkan consumes the map and its data during vkCreateComputePipelines.
        let entry = SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: size_of::<u32>(),
        };
        let value = kind.unwrap_or_default();
        let spec = SpecializationInfo {
            count: 1,
            entries: &entry,
            size: size_of::<u32>(),
            data: (&raw const value).cast(),
        };
        let cinfo = ComputePipelineCreateInfo {
            s_type: ST_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            stage: PipelineShaderStageCreateInfo {
                s_type: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                stage: STAGE_COMPUTE,
                module,
                name: c"main".as_ptr(),
                specialization_info: if kind.is_some() {
                    (&raw const spec).cast()
                } else {
                    std::ptr::null()
                },
            },
            layout: self.layout,
            base_pipeline: 0,
            base_pipeline_index: -1,
        };
        check(
            unsafe { vk.vkCreateComputePipelines(dev, 0, 1, &cinfo, std::ptr::null(), &mut pipeline) },
            "vkCreateComputePipelines",
        )?;
        Ok(pipeline)
    }

    fn projection(&self, w: &VkWeight, gemv: bool) -> H {
        let op = usize::from(gemv);
        let index = w.fmt * 2 + op;
        if self.specialize
            && matches!(w.fmt, 4 | 6)
            && let Some(pair) = self.specialized.get(w.gk as usize)
        {
            return pair[op]
                .get_or_init(|| self.compile(self.modules[index], Some(w.gk)).ok())
                .unwrap_or(self.pipelines[index]);
        }
        self.pipelines[index]
    }

    /// Starts recording the command buffer (which resets it).
    fn begin(&self, st: &State) -> bool {
        let info = CommandBufferBeginInfo {
            s_type: ST_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: COMMAND_BUFFER_ONE_TIME_SUBMIT,
            inheritance: std::ptr::null(),
        };
        unsafe { self.core.vk.vkBeginCommandBuffer(st.cmd, &info) == 0 }
    }

    /// Ends the command buffer, submits it and waits for it to finish.
    fn run(&self, st: &State) -> bool {
        let vk = &self.core.vk;
        let submit = SubmitInfo {
            s_type: ST_SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            wait_semaphores: std::ptr::null(),
            wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            command_buffers: &st.cmd,
            signal_semaphore_count: 0,
            signal_semaphores: std::ptr::null(),
        };
        unsafe {
            vk.vkEndCommandBuffer(st.cmd) == 0
                && vk.vkQueueSubmit(self.core.queue, 1, &submit, 0) == 0
                && vk.vkQueueWaitIdle(self.core.queue) == 0
        }
    }

    /// Orders the commands after it behind the writes of the commands before it.
    fn barrier(&self, st: &State, from: (u32, u32), to: (u32, u32)) {
        let b = MemoryBarrier {
            s_type: ST_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access: from.1,
            dst_access: to.1,
        };
        unsafe {
            self.core
                .vk
                .vkCmdPipelineBarrier(st.cmd, from.0, to.0, 0, 1, &b, 0, std::ptr::null(), 0, std::ptr::null())
        };
    }

    /// Copies `parts` (destination offset, bytes) into `buf`: straight into its mapping, or
    /// through the staging buffer when it is device-local.
    fn fill(&self, st: &mut State, buf: &Buf, parts: &[(u64, &[u8])]) -> bool {
        if !buf.ptr.is_null() {
            for (off, bytes) in parts {
                // SAFETY: the parts lie within the buffer (the caller sized it for them).
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.ptr.add(*off as usize), bytes.len()) };
            }
            return true;
        }
        if st.up.buffer == 0 {
            let size = UPLOAD_STAGE.min(self.alloc_limit);
            match self.core.create_buf(size, USAGE_TRANSFER_SRC, Place::Host, true, None) {
                Some(b) => st.up = b,
                None => return false,
            }
        }
        // Every nonempty part starts at the end of its predecessor. A
        // multiple of eight rows ensures the parts are whole words.
        // Fill a staging window across part boundaries. Scales, offsets and
        // IQ tables can travel with the weights in one queue submission.
        let cap = st.up.size as usize & !3;
        if cap == 0 {
            return false;
        }
        // A restored expert bank can arrive in several disjoint contiguous
        // ranges. Never overwrite the previous range at a staging boundary.
        let Some(&(first, _)) = parts.first() else {
            return true;
        };
        let len = parts.iter().map(|(off, data)| *off as usize + data.len()).max().unwrap();
        debug_assert!(len <= buf.size as usize && first.is_multiple_of(4));
        for start in (first as usize..len).step_by(cap) {
            let end = len.min(start.saturating_add(cap));
            let mut written = 0;
            for &(off, bytes) in parts {
                let off = off as usize;
                let lo = off.max(start);
                let hi = (off + bytes.len()).min(end);
                if lo >= hi {
                    continue;
                }
                // SAFETY: each destination range is in this mapped window,
                // and the source is its intersection with this part.
                unsafe {
                    let dst = st.up.ptr.add(lo - start);
                    std::ptr::copy_nonoverlapping(bytes.as_ptr().add(lo - off), dst, hi - lo);
                }
                written = written.max(hi - start);
            }
            if written == 0 {
                continue;
            }
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: start as u64,
                size: written as u64,
            };
            if !self.begin(st) {
                return false;
            }
            unsafe { self.core.vk.vkCmdCopyBuffer(st.cmd, st.up.buffer, buf.buffer, 1, &region) };
            if !self.run(st) {
                return false;
            }
        }
        true
    }

    /// Device copy of a weight matrix. Decline unsupported formats and shapes, and
    /// weights that do not fit in the device's remaining memory.
    fn upload_weight(&self, w: &WeightRef, n_out: usize, n_in: usize) -> Option<VkWeight> {
        fn bytes<T>(v: &[T]) -> &[u8] {
            // SAFETY: plain numeric data viewed as bytes.
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        // The F16 kernel covers partial tiles, in groups of eight.
        let half = matches!(w,WeightRef::Gguf(m) if m.kind==crate::ggml::GgmlType::F16);
        // DeltaNet's small alpha and beta projections are GEMV-only.
        let short = self.whole_steps && n_out < TILE;
        if n_out == 0
            || !n_out.is_multiple_of(if half || short { MV_ROWS } else { TILE })
            || n_in == 0
            || !n_in.is_multiple_of(if half { 8 } else { 32 })
            || n_out > u32::MAX as usize
            || n_in > u32::MAX as usize / 2
        {
            return None;
        }
        let grid = match w {
            WeightRef::Gguf(m) => iq_grid(m.kind),
            _ => &[],
        };
        // The values, scales and offsets with their bytes per row.
        let (fmt, q, s, o, gpr, gk): (usize, &[u8], &[u8], &[u8], usize, usize) = match w {
            WeightRef::Gguf(m) if (m.n_out, m.n_in) == (n_out, n_in) && m.block_scales.is_none() => {
                use crate::ggml::GgmlType::*;
                if !n_in.is_multiple_of(m.kind.block_size()) || m.x4 && !crate::ggml::can_interleave(m.kind, n_out, n_in) {
                    return None;
                }
                let stride = (n_in / m.kind.block_size()).checked_mul(m.kind.type_size())?;
                if m.data.len() != n_out.checked_mul(stride)? {
                    return None;
                }
                match m.kind {
                    BF16 => (0, &m.data[..], &[], &[], 0, 0),
                    F16 => (5, &m.data[..], &[], &[], 0, 0),
                    _ if !grid.is_empty() => (6, &m.data[..], &[], &[], stride, m.kind as usize),
                    F32 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ4_NL | IQ4_XS | MXFP4 => {
                        (4, &m.data[..], &[], &[], stride, m.kind as usize)
                    }
                    _ => return None,
                }
            }
            WeightRef::Bf16(v) => (0, bytes(v), &[], &[], 0, 0),
            WeightRef::Q8(m) if (m.n_out, m.n_in) == (n_out, n_in) => (1, bytes(&m.q[..]), bytes(&m.scales[..]), &[], 0, 0),
            WeightRef::Q4(m) if (m.n_out, m.n_in) == (n_out, n_in) => match &m.offsets {
                None => (2, &m.q[..], bytes(&m.scales[..]), &[], 0, 0),
                Some(off) if off.group > 0 && off.group.is_multiple_of(32) && n_in.is_multiple_of(off.group) => (
                    3,
                    &m.q[..],
                    bytes(&m.scales[..]),
                    bytes(&off.v[..]),
                    n_in / off.group,
                    off.group / 32,
                ),
                Some(_) => return None,
            },
            _ => return None,
        };
        let (q_row, s_row, o_row) = (q.len() / n_out, s.len() / n_out, o.len() / n_out);
        if q.len() != q_row * n_out
            || s.len() != s_row * n_out
            || o.len() != o_row * n_out
            || q_row != [n_in * 2, n_in, n_in / 2, n_in / 2, gpr, n_in * 2, gpr][fmt]
            || s_row != [0, n_in / 8, n_in / 16, n_in / 16, 0, 0, 0][fmt]
            || o_row != if fmt == 3 { gpr * 2 } else { 0 }
        {
            return None;
        }
        // Whole tiles of rows per chunk, within the binding, allocation and dispatch limits.
        // CPU kernels can interleave groups of four GGUF rows. Restore the file layout
        // in bounded chunks, without a model-sized copy or altering the CPU's view.
        let interleaved = match w {
            WeightRef::Gguf(m) if m.x4 => Some(*m),
            _ => None,
        };
        let mut limit = self.range_limit.min(self.alloc_limit) as usize;
        if interleaved.is_some() {
            limit = limit.min(UPLOAD_STAGE as usize);
        }
        // Both kernels use the same chunks. Bound the tighter GEMV dispatch and the
        // shader's 32-bit element index even for drivers allowing very large bindings.
        let per_chunk = (limit.saturating_sub(16 + grid.len()) / (q_row + s_row + o_row))
            .min((self.max_groups[0] as usize).saturating_mul(MV_ROWS))
            .min(u32::MAX as usize / n_in)
            / TILE
            * TILE;
        if per_chunk == 0 {
            return None;
        }
        let mut dw = VkWeight {
            core: self.core.clone(),
            fmt,
            n_out,
            n_in,
            gpr: gpr as u32,
            gk: gk as u32,
            chunks: Vec::with_capacity(n_out.div_ceil(per_chunk)),
        };
        let (usage, place) = if self.staged {
            (USAGE_STORAGE | USAGE_TRANSFER_DST, Place::Device)
        } else {
            (USAGE_STORAGE, Place::Shared)
        };
        let mut row0 = 0;
        let mut plain = Vec::new();
        while row0 < n_out {
            let rows = per_chunk.min(n_out - row0);
            // Each part starts on a word (the row counts are multiples of 64, so only odd
            // lengths of 16-bit scales per row could end off one).
            let s_off = (rows * q_row).next_multiple_of(4);
            let o_off = (s_off + rows * s_row + grid.len()).next_multiple_of(4);
            let size = (o_off + rows * o_row).next_multiple_of(16);
            let values = if let Some(m) = interleaved {
                // Reuse a single bounded chunk and keep the queue unlocked
                // while CPU workers restore the GGUF order.
                plain.resize(rows * q_row, 0);
                crate::ggml::repack::restore_rows(m, row0, &mut plain);
                plain.as_slice()
            } else {
                &q[row0 * q_row..(row0 + rows) * q_row]
            };
            let mut st = self.st.lock().unwrap();
            // Dropping `dw` on failure frees the chunks made so far.
            let mut buf = self.core.create_buf(size as u64, usage, place, !self.staged, Some(VRAM_RESERVE))?;
            let ok = self.fill(
                &mut st,
                &buf,
                &[
                    (0, values),
                    (s_off as u64, &s[row0 * s_row..(row0 + rows) * s_row]),
                    (s_off as u64, grid),
                    (o_off as u64, &o[row0 * o_row..(row0 + rows) * o_row]),
                ],
            );
            if !buf.ptr.is_null() {
                unsafe { self.core.vk.vkUnmapMemory(self.core.dev, buf.memory) };
                buf.ptr = std::ptr::null_mut();
            }
            dw.chunks.push(Chunk {
                buf,
                row0,
                rows,
                s_off: s_off as u64,
                o_off: o_off as u64,
            });
            if !ok {
                return None;
            }
            row0 += rows;
        }
        Some(dw)
    }

    /// At least `need` descriptor sets in `st.sets`.
    fn ensure_sets(&self, st: &mut State, need: usize) -> bool {
        let vk = &self.core.vk;
        while st.sets.len() < need {
            let size = DescriptorPoolSize {
                ty: DESCRIPTOR_STORAGE_BUFFER,
                count: 3 * SETS_PER_POOL,
            };
            let info = DescriptorPoolCreateInfo {
                s_type: ST_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                max_sets: SETS_PER_POOL,
                pool_size_count: 1,
                pool_sizes: &size,
            };
            let mut pool = 0;
            if unsafe { vk.vkCreateDescriptorPool(self.core.dev, &info, std::ptr::null(), &mut pool) } != 0 {
                return false;
            }
            st.pools.push(pool);
            let layouts = [self.set_layout; SETS_PER_POOL as usize];
            let ainfo = DescriptorSetAllocateInfo {
                s_type: ST_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                pool,
                count: SETS_PER_POOL,
                set_layouts: layouts.as_ptr(),
            };
            let mut sets = [0 as H; SETS_PER_POOL as usize];
            if unsafe { vk.vkAllocateDescriptorSets(self.core.dev, &ainfo, sets.as_mut_ptr()) } != 0 {
                return false;
            }
            st.sets.extend_from_slice(&sets);
        }
        true
    }

    fn update_sets(&self, st: &mut State, infos: &[DescriptorBufferInfo]) {
        // Individual matmuls also use the start of this descriptor pool.
        st.decode_bindings = None;
        self.stats.bindings.fetch_add(1, Ordering::Relaxed);
        let vk = &self.core.vk;
        let writes: Vec<WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| WriteDescriptorSet {
                s_type: ST_WRITE_DESCRIPTOR_SET,
                p_next: std::ptr::null(),
                dst_set: st.sets[i / 3],
                dst_binding: (i % 3) as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: DESCRIPTOR_STORAGE_BUFFER,
                image_info: std::ptr::null(),
                buffer_info: info,
                texel_buffer_view: std::ptr::null(),
            })
            .collect();
        unsafe { vk.vkUpdateDescriptorSets(self.core.dev, writes.len() as u32, writes.as_ptr(), 0, std::ptr::null()) };
    }

    /// Staging buffers of at least `x_bytes` and `y_bytes` (grown with room to spare, within
    /// the allocation limit).
    fn ensure_staging(&self, st: &mut State, x_bytes: u64, y_bytes: u64, staged: bool) -> bool {
        self.ensure_buffers(st, [x_bytes, y_bytes], if staged { [x_bytes, y_bytes] } else { [0, 0] })
    }

    fn ensure_buffers(&self, st: &mut State, [hx, hy]: [u64; 2], [dx, dy]: [u64; 2]) -> bool {
        let all = USAGE_STORAGE | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST;
        let host = if self.staged { Place::Host } else { Place::Shared };
        let grow = |b: &mut Buf, need: u64, place: Place, map: bool| -> bool {
            if b.size >= need {
                return true;
            }
            self.core.destroy_buf(b);
            let cap = (need * 2).min(self.alloc_limit).max(need);
            match self
                .core
                .create_buf(cap, all, place, map, None)
                .or_else(|| self.core.create_buf(need, all, place, map, None))
            {
                Some(n) => {
                    *b = n;
                    true
                }
                None => false,
            }
        };
        grow(&mut st.xh, hx, host, true)
            && grow(&mut st.yh, hy, host, true)
            && grow(&mut st.xd, dx, Place::Device, false)
            && grow(&mut st.yd, dy, Place::Device, false)
    }

    /// Keep the allocation live while letting another thread submit work.
    fn detach(&self, buf: &mut Buf) -> Allocation {
        Allocation {
            core: self.core.clone(),
            buf: std::mem::take(buf),
        }
    }

    fn recycle_output(&self, mut output: Allocation) {
        let mut st = self.st.lock().unwrap();
        if st.yh.size < output.buf.size {
            std::mem::swap(&mut st.yh, &mut output.buf);
        }
    }

    /// One submission: the jobs' matmuls over tokens `x` (`[t, n_in]`), results into the first
    /// `t` rows of each job's `y` from row `row` on.
    fn pass(&self, x: &[f32], n_in: usize, jobs: &mut [Job], row: usize, gemv: bool) -> bool {
        let vk = &self.core.vk;
        let t = x.len() / n_in;
        let (rows, tokens) = if gemv { (MV_ROWS, 1) } else { (TILE, TILE) };
        let t_pad = t.next_multiple_of(tokens);
        let x_bytes = t_pad * n_in * 4;
        // The next output's storage-buffer binding needs up to 256-byte
        // alignment even after a short matrix with a partial tile.
        let y_bytes: usize = jobs.iter().map(|j| (t_pad * j.n_out * 4).next_multiple_of(256)).sum();
        let n_dispatch: usize = jobs
            .iter()
            .map(|j| j.dev.downcast_ref::<Arc<VkWeight>>().unwrap().chunks.len())
            .sum();
        // A small product can read and write the coherent host buffers directly,
        // keeping just the weights in VRAM. Avoid two copies and two pipeline barriers.
        let staged = self.staged && (!gemv || x_bytes + y_bytes > 64 << 10);
        let large_out = || jobs.iter().any(|j| t * j.n_out >= COPY_MIN);
        let permit = if staged && !gemv && (x.len() >= COPY_MIN || large_out()) && crate::pool::current().is_some_and(|p| p.threads() > 1) {
            self.parallel_copy.try_lock().ok()
        } else {
            None
        };
        let parallel_in = permit.is_some() && x.len() >= COPY_MIN;
        let parallel_out = permit.is_some() && large_out();
        let mut guard = self.st.lock().unwrap();
        let t0 = Instant::now();
        if parallel_in {
            if !self.ensure_staging(&mut guard, x_bytes as u64, 0, false) {
                return false;
            }
            // Never wait for CPU workers under the queue lock. A worker
            // might itself be trying to submit to this device.
            let mut input = self.detach(&mut guard.xh);
            drop(guard);
            input.write_prompt(x);
            guard = self.st.lock().unwrap();
            std::mem::swap(&mut guard.xh, &mut input.buf);
        }
        // Recheck every buffer and descriptor after reacquiring the queue.
        let st = &mut *guard;
        if !self.ensure_staging(st, x_bytes as u64, y_bytes as u64, staged) || !self.ensure_sets(st, n_dispatch) {
            return false;
        }
        // SAFETY: xh holds x_bytes and is mapped. Pad only the incomplete tile.
        unsafe {
            if !parallel_in {
                std::ptr::copy_nonoverlapping(x.as_ptr(), st.xh.ptr.cast::<f32>(), x.len());
            }
            std::ptr::write_bytes(st.xh.ptr.add(t * n_in * 4), 0, (t_pad - t) * n_in * 4);
        }
        let (xb, yb) = if staged {
            (st.xd.buffer, st.yd.buffer)
        } else {
            (st.xh.buffer, st.yh.buffer)
        };

        // One descriptor set per dispatch (a job's weight chunk), written before recording.
        let mut infos = Vec::with_capacity(3 * n_dispatch);
        let mut y_off = 0u64;
        for j in jobs.iter() {
            let dw = j.dev.downcast_ref::<Arc<VkWeight>>().unwrap();
            let y_len = (t_pad * j.n_out * 4) as u64;
            for c in &dw.chunks {
                infos.push(DescriptorBufferInfo {
                    buffer: c.buf.buffer,
                    offset: 0,
                    range: c.buf.size,
                });
                infos.push(DescriptorBufferInfo {
                    buffer: xb,
                    offset: 0,
                    range: x_bytes as u64,
                });
                infos.push(DescriptorBufferInfo {
                    buffer: yb,
                    offset: y_off,
                    range: y_len,
                });
            }
            y_off += y_len.next_multiple_of(256);
        }
        self.update_sets(st, &infos);

        if !self.begin(st) {
            return false;
        }
        if staged {
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: x_bytes as u64,
            };
            unsafe { vk.vkCmdCopyBuffer(st.cmd, st.xh.buffer, st.xd.buffer, 1, &region) };
            self.barrier(
                st,
                (PIPELINE_STAGE_TRANSFER, ACCESS_TRANSFER_WRITE),
                (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_READ),
            );
        }
        let mut set = 0;
        let mut regions = Vec::with_capacity(jobs.len());
        let mut y_off = 0u64;
        for j in jobs.iter() {
            let dw = j.dev.downcast_ref::<Arc<VkWeight>>().unwrap();
            unsafe { vk.vkCmdBindPipeline(st.cmd, BIND_POINT_COMPUTE, self.projection(dw, gemv)) };
            for c in &dw.chunks {
                let push = Push {
                    n_out: dw.n_out as u32,
                    n_in: n_in as u32,
                    row0: c.row0 as u32,
                    s_base: (c.s_off / 4) as u32,
                    o_base: (c.o_off / 4) as u32,
                    gpr: dw.gpr,
                    gk: dw.gk,
                };
                unsafe {
                    vk.vkCmdBindDescriptorSets(st.cmd, BIND_POINT_COMPUTE, self.layout, 0, 1, &st.sets[set], 0, std::ptr::null());
                    vk.vkCmdPushConstants(
                        st.cmd,
                        self.layout,
                        STAGE_COMPUTE,
                        0,
                        std::mem::size_of::<Push>() as u32,
                        &push as *const Push as *const c_void,
                    );
                    vk.vkCmdDispatch(st.cmd, c.rows.div_ceil(rows) as u32, (t_pad / tokens) as u32, 1);
                }
                set += 1;
            }
            // Only the real tokens come back.
            regions.push(BufferCopy {
                src_offset: y_off,
                dst_offset: y_off,
                size: (t * j.n_out * 4) as u64,
            });
            y_off += (t_pad * j.n_out * 4).next_multiple_of(256) as u64;
        }
        if staged {
            self.barrier(
                st,
                (PIPELINE_STAGE_COMPUTE, ACCESS_SHADER_WRITE),
                (PIPELINE_STAGE_TRANSFER, ACCESS_TRANSFER_READ),
            );
            unsafe { vk.vkCmdCopyBuffer(st.cmd, st.yd.buffer, st.yh.buffer, regions.len() as u32, regions.as_ptr()) };
        }
        let t1 = Instant::now();
        if !self.run(st) {
            return false;
        }
        let t2 = Instant::now();
        let ptr = st.yh.ptr;
        let output = parallel_out.then(|| self.detach(&mut st.yh));
        if parallel_out {
            drop(guard);
        }
        for (j, r) in jobs.iter_mut().zip(&regions) {
            let dst = &mut j.y[row * j.n_out..(row + t) * j.n_out];
            // SAFETY: the completed submission wrote these floats at an
            // aligned offset. The guard or detached allocation keeps them
            // live and unchanged. Skip the padding between jobs.
            let src = unsafe { std::slice::from_raw_parts(ptr.add(r.src_offset as usize).cast::<f32>(), dst.len()) };
            if parallel_out && dst.len() >= COPY_MIN {
                crate::kernels::for_chunks(dst, COPY_CHUNK, true, |i, block| {
                    block.copy_from_slice(&src[i * COPY_CHUNK..][..block.len()]);
                });
            } else {
                dst.copy_from_slice(src);
            }
        }
        if let Some(output) = output {
            self.recycle_output(output);
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        if gemv {
            self.stats.gemv.fetch_add(1, Ordering::Relaxed);
        }
        self.stats.copy_in_ns.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
        self.stats.gpu_ns.fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
        self.stats.copy_out_ns.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }
}

impl Backend for VulkanBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn stats(&self) -> Option<String> {
        let n = self.stats.calls.load(Ordering::Relaxed);
        if n == 0 {
            return None;
        }
        let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
        Some(format!(
            "{n} submissions ({} GEMV, {} whole steps, {} expert layers, {} descriptor updates): copy-in {:.1} ms, gpu {:.1} ms, copy-out {:.1} ms",
            self.stats.gemv.load(Ordering::Relaxed),
            self.stats.steps.load(Ordering::Relaxed),
            self.stats.routed.load(Ordering::Relaxed),
            self.stats.bindings.load(Ordering::Relaxed),
            ms(&self.stats.copy_in_ns),
            ms(&self.stats.gpu_ns),
            ms(&self.stats.copy_out_ns)
        ))
    }

    fn wants(&self, n_out: usize, n_in: usize, t: usize) -> bool {
        let min_flops = if self.staged { MIN_FLOPS_STAGED } else { MIN_FLOPS_DIRECT };
        if t == 0 || n_in == 0 || n_out == 0 || !n_out.is_multiple_of(MV_ROWS) || !n_in.is_multiple_of(8) {
            return false;
        }
        let elements = n_out.saturating_mul(n_in);
        if t < MIN_T {
            return self.hybrid_decode() && elements >= self.min_gemv;
        }
        2.0 * t as f64 * elements as f64 >= min_flops
    }

    fn kv_half_copies(&self) -> bool {
        // Preserve f32 by default. An explicit half cache also works per
        // session, independently of this process-wide preference.
        self.whole_steps && crate::gpu::kv_fmt_explicit() && crate::gpu::kv_half_enabled() && !crate::gpu::exact_attention()
    }

    fn decodes(&self) -> bool {
        self.whole_steps
    }

    fn decode_plan<'s>(&'s self, g: &crate::gpu::decode::Graph) -> Option<Box<dyn crate::gpu::decode::DecodePlan + 's>> {
        self.whole_steps.then_some(())?;
        Some(Box::new(decode::Plan::new(self, g)?))
    }

    // Only single-token plans are available. Keep drafts requiring cheap
    // multi-token device verification opt-in, as on the host-driven path.
    fn passes_cost_steps(&self) -> bool {
        true
    }

    fn hybrid_decode(&self) -> bool {
        crate::gpu::decode_enabled()
    }

    fn wants_transient(&self, n_out: usize, n_in: usize, t: usize) -> bool {
        t >= MIN_T && self.wants(n_out, n_in, t)
    }

    fn upload(&self, w: &WeightRef, n_out: usize, n_in: usize) -> Option<DeviceWeight> {
        Some(Box::new(Arc::new(self.upload_weight(w, n_out, n_in)?)))
    }

    fn moe_decode(&self) -> bool {
        self.decode_experts && crate::gpu::decode_enabled() && crate::gpu::moe_offload()
    }

    fn upload_moe(
        &self,
        gate: &[WeightRef],
        up: Option<&[WeightRef]>,
        down: &[WeightRef],
        h: usize,
        inter: usize,
        act: crate::gpu::MoeAct,
    ) -> Option<DeviceWeight> {
        self.upload_experts(gate, up, down, h, inter, act)
    }

    fn moe(&self, x: &[f32], t: usize, h: usize, inter: usize, routes: &[Vec<(usize, f32)>], dev: &DeviceWeight, y: &mut [f32]) -> bool {
        let Some(layer) = dev.downcast_ref::<moe::Layer>() else {
            return false;
        };
        self.experts && crate::gpu::moe_offload() && routes.len() == t && layer.matches(self, h, inter) && layer.run(self, x, routes, y)
    }

    fn matmul(&self, x: &[f32], t: usize, n_in: usize, jobs: &mut [Job]) -> bool {
        if jobs.is_empty() || t == 0 || n_in == 0 || x.len() / n_in < t {
            return false;
        }
        let gemv = crate::gpu::asked_rows(t) < MIN_T;
        let (mut widest, mut total) = (0, 0usize);
        for j in jobs.iter() {
            match j.dev.downcast_ref::<Arc<VkWeight>>() {
                Some(dw)
                    if (gemv || dw.fmt == 5 || dw.n_out.is_multiple_of(TILE))
                        && dw.n_out == j.n_out
                        && dw.n_in == n_in
                        && j.y.len() / dw.n_out >= t
                        && Arc::ptr_eq(&dw.core, &self.core) => {}
                _ => return false,
            }
            widest = widest.max(j.n_out);
            total = total.saturating_add(j.n_out.next_multiple_of(TILE));
        }
        // Tokens per submission: x and each job's y within a binding, x and all the y together
        // (one buffer each) within an allocation.
        let (range, alloc) = (self.range_limit as usize / 4, self.alloc_limit as usize / 4);
        // A split batch and a pass shared between sessions must use the same reduction
        // as the original request, including a short tail of a large GEMM.
        let tile = if gemv { 1 } else { TILE };
        let step = (range / n_in.max(widest))
            .min(alloc / n_in.max(total))
            .min((self.max_groups[1] as usize).saturating_mul(tile))
            / tile
            * tile;
        if step == 0 {
            return false;
        }
        let mut row = 0;
        while row < t {
            let n = step.min(t - row);
            if !self.pass(&x[row * n_in..(row + n) * n_in], n_in, jobs, row, gemv) {
                return false;
            }
            row += n;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::quant::{Q4Matrix, QMatrix, dequantize_rows_q4, from_mlx_q4, mlx_dequant_row, quantize_bf16, quantize_q4};

    #[test]
    fn expert_policy_accounts_for_device_and_short_replies() {
        let gb10 = |mode, limit| expert_policy(DEVICE_TYPE_INTEGRATED, "NVIDIA GB10", mode, limit);
        assert_eq!(gb10(None, None), (true, false));
        assert_eq!(gb10(None, Some(8)), (false, false));
        assert_eq!(gb10(None, Some(128)), (false, false));
        assert_eq!(gb10(Some("prompt"), Some(128)), (true, false));
        assert_eq!(gb10(Some("1"), Some(2)), (true, true));
        assert_eq!(gb10(Some("0"), None), (false, false));
        assert_eq!(expert_policy(DEVICE_TYPE_INTEGRATED, "other", None, None), (false, false));
        assert_eq!(expert_policy(DEVICE_TYPE_DISCRETE, "other", None, None), (true, true));
        assert_eq!(expert_policy(DEVICE_TYPE_DISCRETE, "other", Some("prompt"), None), (true, false));
    }

    #[test]
    fn automatic_steps_and_overrides() {
        assert!(choose_steps(DEVICE_TYPE_DISCRETE, "GPU", None, None));
        assert!(choose_steps(DEVICE_TYPE_DISCRETE, "GPU", None, Some(32)));
        assert!(choose_steps(DEVICE_TYPE_INTEGRATED, "NVIDIA GB10", None, None));
        for kind in [0, DEVICE_TYPE_INTEGRATED, 3, DEVICE_TYPE_CPU] {
            assert!(!choose_steps(kind, "other", None, None));
            assert!(choose_steps(kind, "other", Some("1"), Some(1)));
        }
        for n in [0, 1, 8] {
            assert!(!choose_steps(DEVICE_TYPE_DISCRETE, "GPU", None, Some(n)));
            assert!(choose_steps(DEVICE_TYPE_DISCRETE, "GPU", Some("1"), Some(n)));
        }
        assert!(!choose_steps(DEVICE_TYPE_DISCRETE, "GPU", Some("0"), Some(1024)));
        assert!(!choose_steps(DEVICE_TYPE_INTEGRATED, "NVIDIA GB10", Some("0"), None));
    }

    #[test]
    fn only_decode_pipelines_are_optional() {
        for failure in 0..SPIRV.len() {
            let mut warned = false;
            let steps = init_pipelines(true, |i| check(if i == failure { -3 } else { 0 }, "test shader"), |_| warned = true);
            assert_eq!(warned, failure >= STEP_PIPELINE);
            if failure < STEP_PIPELINE {
                assert!(steps.is_err());
            } else {
                assert_eq!(steps.unwrap(), failure >= GDN_PIPELINE);
            }
        }
        for enabled in [false, true] {
            let mut count = 0;
            let steps = init_pipelines(
                enabled,
                |_| {
                    count += 1;
                    Ok(())
                },
                |msg| panic!("{msg}"),
            );
            assert_eq!(steps.unwrap(), enabled);
            assert_eq!(count, if enabled { SPIRV.len() } else { STEP_PIPELINE });
        }
    }

    /// The backend in each memory mode, or nothing without a Vulkan loader or device. With one,
    /// a backend that cannot start fails the tests (it would otherwise never be tested), except
    /// on a device whose compute limits are below the kernel's.
    pub(super) fn backends() -> Vec<VulkanBackend> {
        let plat = crate::platform::detect();
        let Some(g) = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Vulkan) else {
            return Vec::new();
        };
        [true, false]
            .into_iter()
            .filter_map(|staged| match VulkanBackend::with_mode(g.index, Some(staged), None) {
                Ok(b) => Some(b),
                Err(e) if e.to_string().contains("limits too small") => None,
                Err(e) => panic!("{e}"),
            })
            .collect()
    }

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn bf16(n: usize, seed: &mut u64) -> Vec<u16> {
        (0..n).map(|_| (rnd(seed).to_bits() >> 16) as u16).collect()
    }
    /// Token rows of very different magnitudes.
    fn input(t: usize, n: usize, seed: &mut u64) -> Vec<f32> {
        (0..t * n).map(|i| rnd(seed) * [1e-3, 1.0, 300.0, 2e5][(i / n) % 4]).collect()
    }
    /// Worst error of any row relative to that row's largest reference value.
    fn row_err(y: &[f32], r: &[f32], n: usize) -> f32 {
        assert_eq!(y.len(), r.len());
        assert!(y.iter().chain(r).all(|v| v.is_finite()));
        y.chunks(n)
            .zip(r.chunks(n))
            .map(|(a, b)| {
                let m = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                a.iter().zip(b).fold(0f32, |e, (p, q)| e.max((p - q).abs())) / m
            })
            .fold(0f32, f32::max)
    }
    /// `[t, n_out]` product with `[n_out, n_in]` f32 weights, exactly (f64).
    fn gemm_ref(w: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0f32; t * n_out];
        for i in 0..t {
            for o in 0..n_out {
                y[i * n_out + o] = (0..n_in).map(|k| w[o * n_in + k] as f64 * x[i * n_in + k] as f64).sum::<f64>() as f32;
            }
        }
        y
    }
    /// The same product the way the CPU prefill GEMM and the shader form it: one f32 accumulator
    /// per output, one fused multiply-add per input in order.
    fn gemm_fma(w: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0f32; t * n_out];
        for i in 0..t {
            for o in 0..n_out {
                y[i * n_out + o] = (0..n_in).fold(0f32, |a, k| w[o * n_in + k].mul_add(x[i * n_in + k], a));
            }
        }
        y
    }
    fn dense_bf(w: &[u16]) -> Vec<f32> {
        w.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    }
    fn dense_q8(m: &QMatrix) -> Vec<f32> {
        let mut f = vec![0f32; m.n_out * m.n_in];
        for (i, o) in f.iter_mut().enumerate() {
            let (r, k) = (i / m.n_in, i % m.n_in);
            *o = m.q[i] as f32 * m.scales[r * (m.n_in / 32) + k / 32];
        }
        f
    }
    fn dense_q4(m: &Q4Matrix) -> Vec<f32> {
        let mut f = vec![0f32; m.n_out * m.n_in];
        dequantize_rows_q4(m, 0, m.n_out, &mut f);
        f
    }
    fn wref<'a>(w: &'a WeightRef<'a>) -> WeightRef<'a> {
        match w {
            WeightRef::Bf16(v) => WeightRef::Bf16(v),
            WeightRef::Q8(m) => WeightRef::Q8(m),
            WeightRef::Q4(m) => WeightRef::Q4(m),
            WeightRef::Gguf(m) => WeightRef::Gguf(m),
        }
    }
    pub(super) fn run_matmul(be: &VulkanBackend, w: &WeightRef, n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
        let dev = be.upload(w, n_out, n_in).expect("upload");
        let mut y = vec![f32::NAN; t * n_out];
        let mut jobs = [Job {
            w: wref(w),
            dev: &dev,
            n_out,
            y: &mut y,
        }];
        assert!(be.matmul(x, t, n_in, &mut jobs), "matmul declined");
        y
    }
    /// An MLX-style affine matrix and its values straight from `w = scale * q + bias`.
    fn affine(n_out: usize, n_in: usize, group: usize, seed: &mut u64) -> (Q4Matrix, Vec<f32>) {
        let gpr = n_in / group;
        let words: Vec<u32> = (0..n_out * n_in / 8)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (*seed >> 32) as u32
            })
            .collect();
        let to = |v: f32| half::bf16::from_f32(v).to_bits();
        let scales: Vec<u16> = (0..n_out * gpr).map(|_| to(0.002 + rnd(seed).abs() * 0.02)).collect();
        let biases: Vec<u16> = (0..n_out * gpr).map(|_| to(rnd(seed))).collect();
        let m = from_mlx_q4(&words, &scales, &biases, n_out, n_in, group);
        let mut f = vec![0f32; n_out * n_in];
        for r in 0..n_out {
            let wr = &words[r * n_in / 8..(r + 1) * n_in / 8];
            mlx_dequant_row(
                wr,
                &scales[r * gpr..(r + 1) * gpr],
                &biases[r * gpr..(r + 1) * gpr],
                4,
                group,
                &mut f[r * n_in..(r + 1) * n_in],
            );
        }
        (m, f)
    }
    /// Counts the outputs that are not bit-identical.
    fn mismatches(a: &[f32], b: &[f32]) -> usize {
        a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count()
    }

    /// Each format against the exact product of its dequantized weights, against the product
    /// in the kernel's order of operations, and against the CPU kernels.
    #[test]
    fn matmul_matches_cpu_and_reference() {
        for be in backends() {
            // 37 blocks per row: the 16-bit Q4 scales of a row end off a word.
            for (n_out, n_in) in [(128, 512), (64, 37 * 32)] {
                let mut seed = 1;
                let w = bf16(n_out * n_in, &mut seed);
                let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
                let formats = [
                    (WeightRef::Bf16(&w), dense_bf(&w)),
                    (WeightRef::Q8(&q8), dense_q8(&q8)),
                    (WeightRef::Q4(&q4), dense_q4(&q4)),
                ];
                // Whole tiles, a partial tile, and fewer tokens than one tile.
                for t in [64, 150, 37, 1] {
                    let x = input(t, n_in, &mut seed);
                    for (w, dense) in &formats {
                        let y = run_matmul(&be, w, n_out, n_in, &x, t);
                        let e = row_err(&y, &gemm_ref(dense, n_out, n_in, &x, t), n_out);
                        assert!(e < 1e-4, "{} t {t}: error {e} against the reference", be.name);
                        let e = row_err(&y, &gemm_fma(dense, n_out, n_in, &x, t), n_out);
                        assert!(e < 1e-5, "{} t {t}: error {e} against the fma-ordered reference", be.name);
                        // Below 32 tokens the CPU's quantized kernels are the int8 decode ones,
                        // approximate by design: the references above are what binds there.
                        if t < 32 {
                            continue;
                        }
                        let mut c = vec![0f32; t * n_out];
                        match w {
                            WeightRef::Bf16(v) => kernels::matmul(v, n_out, n_in, &x, t, &mut c),
                            WeightRef::Q8(m) => kernels::matmul_quant_multi(&mut [(*m, &mut c[..])], &x, t),
                            WeightRef::Q4(m) => kernels::matmul_quant_multi(&mut [(*m, &mut c[..])], &x, t),
                            WeightRef::Gguf(_) => unreachable!(),
                        }
                        let e = row_err(&y, &c, n_out);
                        assert!(e < 1e-5, "{} t {t}: error {e} against the CPU kernels", be.name);
                    }
                }
            }
        }
    }

    /// Whether this driver's results are bit-identical to the fma-ordered reference (the CPU
    /// prefill GEMM's arithmetic). Not asserted: Vulkan lets a driver compile `fma` unfused.
    /// `cargo test --lib vulkan::tests::bit_identity -- --nocapture` prints what this one does.
    #[test]
    fn bit_identity_report() {
        for be in backends() {
            let (n_out, n_in, t) = (128, 1024, 150);
            let mut seed = 7;
            let w = bf16(n_out * n_in, &mut seed);
            let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
            let (qa, _) = affine(n_out, n_in, 64, &mut seed);
            let x = input(t, n_in, &mut seed);
            for (name, w, dense) in [
                ("bf16", WeightRef::Bf16(&w), dense_bf(&w)),
                ("q8", WeightRef::Q8(&q8), dense_q8(&q8)),
                ("q4", WeightRef::Q4(&q4), dense_q4(&q4)),
                ("affine q4", WeightRef::Q4(&qa), dense_q4(&qa)),
            ] {
                let y = run_matmul(&be, &w, n_out, n_in, &x, t);
                let r = gemm_fma(&dense, n_out, n_in, &x, t);
                println!(
                    "{} staged {} {name}: {} of {} outputs differ from the fma-ordered reference (worst row error {:e})",
                    be.name,
                    be.staged,
                    mismatches(&y, &r),
                    y.len(),
                    row_err(&y, &r, n_out)
                );
            }
        }
    }

    /// Several outputs per input in one submission, of different widths and formats, then a
    /// bigger batch (the staging buffers grow) and a smaller one again.
    #[test]
    fn matmul_batches_and_staging_growth() {
        for be in backends() {
            let n_in = 256;
            let mut seed = 2;
            let (a, b) = (bf16(64 * n_in, &mut seed), bf16(192 * n_in, &mut seed));
            let q4 = quantize_q4(&b, 192, n_in);
            let (wa, wb) = (WeightRef::Bf16(&a), WeightRef::Q4(&q4));
            let (da, db) = (be.upload(&wa, 64, n_in).unwrap(), be.upload(&wb, 192, n_in).unwrap());
            let (ra, rb) = (dense_bf(&a), dense_q4(&q4));
            for t in [1, 40, 700, 15, 40, 3] {
                let x = input(t, n_in, &mut seed);
                let (mut ya, mut yb) = (vec![0f32; t * 64], vec![0f32; t * 192]);
                let mut jobs = [
                    Job {
                        w: wref(&wa),
                        dev: &da,
                        n_out: 64,
                        y: &mut ya,
                    },
                    Job {
                        w: wref(&wb),
                        dev: &db,
                        n_out: 192,
                        y: &mut yb,
                    },
                ];
                assert!(be.matmul(&x, t, n_in, &mut jobs));
                assert!(row_err(&ya, &gemm_ref(&ra, 64, n_in, &x, t), 64) < 1e-4);
                assert!(row_err(&yb, &gemm_ref(&rb, 192, n_in, &x, t), 192) < 1e-4);
            }
        }
    }

    #[test]
    fn affine_q4_matmul_matches_mlx_definition() {
        for be in backends() {
            let (n_out, n_in) = (128, 512);
            let mut seed = 3;
            // MLX's group of 64, and groups of one block and of the whole row.
            for group in [64, 32, 512] {
                let (m, truth) = affine(n_out, n_in, group, &mut seed);
                assert!(m.offsets.is_some());
                for t in [1, 7, 64, 150, 37] {
                    let x = input(t, n_in, &mut seed);
                    let y = run_matmul(&be, &WeightRef::Q4(&m), n_out, n_in, &x, t);
                    // The offset and the f16 scale are rounded from the definition's values.
                    let e = row_err(&y, &gemm_ref(&dense_q4(&m), n_out, n_in, &x, t), n_out);
                    assert!(e < 1e-4, "group {group} t {t}: error {e} against the dequantized matrix");
                    let e = row_err(&y, &gemm_ref(&truth, n_out, n_in, &x, t), n_out);
                    assert!(e < 2e-2, "group {group} t {t}: error {e} against w = scale * q + bias");
                    if t < 32 {
                        continue;
                    }
                    let mut c = vec![0f32; t * n_out];
                    kernels::matmul_quant_multi(&mut [(&m, &mut c[..])], &x, t);
                    let e = row_err(&y, &c, n_out);
                    assert!(e < 1e-5, "group {group} t {t}: error {e} against the CPU kernels");
                }
            }
        }
    }

    fn qbuf<T: Copy>(v: &[T]) -> crate::quant::QBuf<T> {
        let mut p = crate::quant::PageVec::<T>::zeroed(v.len());
        // SAFETY: `p` holds `v.len()` elements.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.as_mut_ptr(), v.len()) };
        p.into()
    }

    /// The shader's hand-written f16 decoding, on every finite f16 scale (subnormals included):
    /// row r, block b has scale bits `r * 512 + b` and a single nonzero weight.
    #[test]
    fn q4_scales_decode_every_finite_f16() {
        for be in backends() {
            let (n_out, bpr) = (128, 512);
            let n_in = bpr * 32;
            let scales: Vec<u16> = (0..n_out * bpr).map(|i| i as u16).collect();
            // Element 0 of every block is 1 (stored 9), the others 0 (stored 8).
            let mut q = vec![0x88u8; n_out * n_in / 2];
            for blk in q.chunks_mut(16) {
                blk[0] = 0x89;
            }
            let m = Q4Matrix {
                q: qbuf(&q),
                scales: qbuf(&scales),
                n_out,
                n_in,
                offsets: None,
            };
            // Token b reads block b's first element.
            let t = bpr;
            let mut x = vec![0f32; t * n_in];
            for b in 0..bpr {
                x[b * n_in + b * 32] = 1.0;
            }
            let y = run_matmul(&be, &WeightRef::Q4(&m), n_out, n_in, &x, t);
            for r in 0..n_out {
                for b in 0..bpr {
                    let h = (r * bpr + b) as u16;
                    let want = half::f16::from_bits(h).to_f32();
                    let got = y[b * n_out + r];
                    // Compared as values: the sum of the row's products is +0 for a scale of -0.
                    if want.is_finite() {
                        assert_eq!(got, want, "f16 {h:#06x}");
                    }
                }
            }
        }
    }

    /// Weights split over several buffers (a small binding limit) and batches run in several
    /// token ranges (a small allocation limit) give the results of the unsplit path.
    #[test]
    fn chunked_weights_and_token_ranges_match_unsplit() {
        for mut be in backends() {
            let (n_out, n_in, t) = (448, 256, 300);
            let mut seed = 5;
            let w = bf16(n_out * n_in, &mut seed);
            let (q8, q4) = (quantize_bf16(&w, n_out, n_in), quantize_q4(&w, n_out, n_in));
            let (qa, _) = affine(n_out, n_in, 64, &mut seed);
            let x = input(t, n_in, &mut seed);
            let formats = [WeightRef::Bf16(&w), WeightRef::Q8(&q8), WeightRef::Q4(&q4), WeightRef::Q4(&qa)];
            let whole: Vec<Vec<f32>> = formats.iter().map(|w| run_matmul(&be, w, n_out, n_in, &x, t)).collect();
            // Force boundaries inside both values and scales. The last
            // staging window can also contain the affine offsets.
            if be.staged {
                be.st.get_mut().unwrap().up.size = (8 << 10) + 36;
            }
            let (range, alloc) = (be.range_limit, be.alloc_limit);
            for (w, r) in formats.iter().zip(&whole) {
                // Within 40 KiB: 64 rows of bf16 (512 bytes each) per chunk, so 7 chunks; 128
                // rows of Q8 (288 bytes), 256 of Q4 (144 bytes, 152 with offsets).
                be.range_limit = 40 << 10;
                let dev = be.upload(w, n_out, n_in).expect("upload");
                be.range_limit = range;
                let chunks = dev.downcast_ref::<Arc<VkWeight>>().unwrap().chunks.len();
                assert!(chunks >= 2, "{chunks} chunk(s)");
                if matches!(w, WeightRef::Bf16(_)) {
                    assert_eq!(chunks, 7);
                }
                // x of 64 tokens is 64 KiB, y 112 KiB: one tile of tokens per submission.
                be.alloc_limit = 128 << 10;
                let before = be.stats.calls.load(Ordering::Relaxed);
                let mut y = vec![f32::NAN; t * n_out];
                let mut jobs = [Job {
                    w: wref(w),
                    dev: &dev,
                    n_out,
                    y: &mut y,
                }];
                assert!(be.matmul(&x, t, n_in, &mut jobs));
                assert_eq!(be.stats.calls.load(Ordering::Relaxed) - before, 5, "submissions");
                assert_eq!(mismatches(&y, r), 0, "split results differ");
                be.alloc_limit = alloc;
            }
            // A matrix whose single tile of rows exceeds the limit is declined, as is a batch
            // whose single tile of tokens does.
            be.range_limit = 16 << 10;
            assert!(be.upload(&formats[0], n_out, n_in).is_none());
            be.range_limit = range;
            let dev = be.upload(&formats[0], n_out, n_in).unwrap();
            be.alloc_limit = 16 << 10;
            let mut y = vec![0f32; t * n_out];
            let mut jobs = [Job {
                w: wref(&formats[0]),
                dev: &dev,
                n_out,
                y: &mut y,
            }];
            assert!(!be.matmul(&x, t, n_in, &mut jobs));
        }
    }

    /// Shapes and weights the kernel does not take are declined, never miscomputed.
    #[test]
    fn declines_what_it_cannot_run() {
        for be in backends() {
            let mut seed = 6;
            let w = bf16(64 * 64, &mut seed);
            // Rows not a multiple of 64, inputs not a multiple of 32, a wrong length.
            assert!(be.upload(&WeightRef::Bf16(&w[..63 * 64]), 63, 64).is_none());
            assert!(be.upload(&WeightRef::Bf16(&w[..64 * 48]), 64, 48).is_none());
            assert!(be.upload(&WeightRef::Bf16(&w[..64 * 32]), 64, 64).is_none());
            assert!(!be.wants(64, 64, 15) && !be.wants(63, 4096, 4096) && !be.wants(4096, 47, 4096));
            assert!(be.wants(4096, 4096, 64));
            // A weight of another shape than the job's, and too short an output.
            let dev = be.upload(&WeightRef::Bf16(&w), 64, 64).unwrap();
            let x = input(16, 64, &mut seed);
            let mut y = vec![0f32; 16 * 64];
            fn job<'a>(w: &'a [u16], dev: &'a DeviceWeight, y: &'a mut [f32]) -> Job<'a> {
                Job {
                    w: WeightRef::Bf16(w),
                    dev,
                    n_out: 64,
                    y,
                }
            }
            assert!(!be.matmul(&x, 16, 32, &mut [job(&w, &dev, &mut y)]));
            assert!(!be.matmul(&x, 16, 64, &mut [job(&w, &dev, &mut y[..15 * 64])]));
            assert!(!be.matmul(&x[..15 * 64], 16, 64, &mut [job(&w, &dev, &mut y)]));
            assert!(be.matmul(&x, 16, 64, &mut [job(&w, &dev, &mut y)]));
        }
    }

    #[test]
    fn short_rows_keep_the_same_reduction_when_combined_or_split() {
        for mut be in backends() {
            let mut seed = 17;
            let (n, k, t) = (320, 352, 19);
            let w = bf16(n * k, &mut seed);
            let x = input(t, k, &mut seed);
            let wr = WeightRef::Bf16(&w);
            let alone: Vec<_> = x.chunks_exact(k).flat_map(|row| run_matmul(&be, &wr, n, k, row, 1)).collect();
            assert!(row_err(&alone, &gemm_ref(&dense_bf(&w), n, k, &x, t), n) < 1e-5);
            // 80 rows per dispatch, rounded down to 64. Three tokens at a time.
            be.max_groups = [10, 3];
            let before = be.stats.gemv.load(Ordering::Relaxed);
            let joined = crate::gpu::rows_as(t, 1, || run_matmul(&be, &wr, n, k, &x, t));
            assert_eq!(be.stats.gemv.load(Ordering::Relaxed) - before, t.div_ceil(3) as u64);
            assert_eq!(joined, alone);
            // The last three tokens in a split prompt pass still use GEMM.
            let t = 67;
            let x = input(t, k, &mut seed);
            let prompt = run_matmul(&be, &wr, n, k, &x, t);
            be.max_groups[1] = 1;
            assert_eq!(run_matmul(&be, &wr, n, k, &x, t), prompt);
        }
    }

    #[test]
    fn short_rows_decline_transient_uploads_and_malformed_scales() {
        for be in backends() {
            assert!(!be.wants_transient(131072, 4096, 1));
            assert!(be.wants_transient(4096, 4096, 64));
            let mut m = quantize_q4(&[0; 64 * 64], 64, 64);
            m.scales = qbuf(&[0; 64]);
            assert!(be.upload(&WeightRef::Q4(&m), 64, 64).is_none());
        }
    }

    #[test]
    fn routed_expert_banks_match_the_weighted_host_sum() {
        use crate::ggml::{GgmlType, GgmlType::*, GgufMatrix, random_blocks};
        use crate::gpu::MoeAct;
        fn bank(kind: GgmlType, rows: usize, cols: usize, seed: &mut u64) -> Vec<GgufMatrix> {
            (0..3)
                .map(|_| {
                    let raw = random_blocks(kind, rows * cols / kind.block_size(), seed);
                    GgufMatrix::from_bytes(kind, &raw, rows, cols).unwrap()
                })
                .collect()
        }
        fn product(m: &GgufMatrix, x: &[f32]) -> Vec<f32> {
            let mut dense = vec![0.; m.n_out * m.n_in];
            m.dequantize_rows(0, m.n_out, &mut dense);
            gemm_ref(&dense, m.n_out, m.n_in, x, 1)
        }
        let (h, mi) = (512, 256);
        for mut be in backends() {
            be.experts = true;
            let mut seed = 41;
            for (split, kind, dk, act) in [
                (true, Q4_K, Q6_K, MoeAct::Silu),
                (false, IQ2_S, IQ4_XS, MoeAct::GeluTanh),
                (true, Q8_0, Q5_K, MoeAct::SiluClamp(0.2)),
                (false, BF16, BF16, MoeAct::Silu),
            ] {
                let gates = bank(kind, if split { mi } else { 2 * mi }, h, &mut seed);
                let ups = bank(kind, mi, h, &mut seed);
                let downs = bank(dk, h, mi, &mut seed);
                let gate: Vec<_> = gates.iter().map(WeightRef::Gguf).collect();
                let up: Vec<_> = ups.iter().map(WeightRef::Gguf).collect();
                let down: Vec<_> = downs.iter().map(WeightRef::Gguf).collect();
                let up = split.then_some(up.as_slice());
                let dev = be.upload_moe(&gate, up, &down, h, mi, act).unwrap();
                let routes = [
                    vec![(2, 0.25), (0, 0.75)],
                    vec![],
                    vec![(1, 1.0)],
                    vec![(0, 0.6), (2, 0.4), (1, -0.1)],
                ];
                let x: Vec<_> = (0..h * routes.len()).map(|_| rnd(&mut seed) * 0.1).collect();
                let mut reference = vec![0.125; routes.len() * h];
                for (i, choices) in routes.iter().enumerate() {
                    let row = &x[i * h..(i + 1) * h];
                    for &(e, w) in choices {
                        let mut g = product(&gates[e], row);
                        let mut u = if split { product(&ups[e], row) } else { g.split_off(mi) };
                        act.apply_serial(&mut g, &mut u);
                        for (v, c) in reference[i * h..].iter_mut().zip(product(&downs[e], &g)) {
                            *v += w * c;
                        }
                    }
                }
                for t in [1, routes.len(), 1] {
                    let mut out = vec![0.125; t * h];
                    assert!(be.moe(&x, t, h, mi, &routes[..t], &dev, &mut out));
                    let err = row_err(&out, &reference[..t * h], h);
                    assert!(err < 2e-5, "{kind} {dk} t={t} staged={}: {err}", be.staged);
                }
                // Cross the 32-slot tail for every expert. Empty routes
                // still have an output row. Joined decode keeps its sums.
                let many: Vec<_> = routes.iter().cycle().take(73).cloned().collect();
                let t = many.len();
                let rows: Vec<_> = x.iter().copied().cycle().take(t * h).collect();
                let reference: Vec<_> = reference.iter().copied().cycle().take(t * h).collect();
                let mut full = vec![0.125; t * h];
                assert!(be.moe(&rows, t, h, mi, &many, &dev, &mut full));
                let err = row_err(&full, &reference, h);
                assert!(err < 2e-5, "grouped {kind} {dk} staged={}: {err}", be.staged);
                let mut short = vec![0.125; routes.len() * h];
                assert!(be.moe(&x, routes.len(), h, mi, &routes, &dev, &mut short));
                let mut joined = vec![0.125; t * h];
                assert!(crate::gpu::rows_as(t, 1, || be.moe(&rows, t, h, mi, &many, &dev, &mut joined)));
                assert!(joined.iter().eq(short.iter().cycle().take(joined.len())));
                if kind == Q4_K {
                    // A CPU-interleaved expert between plain ones must not
                    // change the weights on either side or overwrite a row.
                    let repacked = gates[1].to_interleaved().unwrap();
                    assert!(repacked.x4);
                    let mut mixed: Vec<_> = gates.iter().map(WeightRef::Gguf).collect();
                    mixed[1] = WeightRef::Gguf(&repacked);
                    let other = be.upload_moe(&mixed, up, &down, h, mi, act).unwrap();
                    let mut y = vec![0.125; t * h];
                    assert!(be.moe(&rows, t, h, mi, &many, &other, &mut y));
                    assert_eq!(y, full);
                }
                let mut out = vec![0.125; h];
                assert!(!be.moe(&x, 1, h, mi, &[vec![(3, 1.)]], &dev, &mut out));
                assert!(!be.moe(&x[..h - 1], 1, h, mi, &routes[..1], &dev, &mut out));
                assert!(!be.moe(&x, 2, h, mi, &routes[..2], &dev, &mut out));
                assert!(!be.moe(&x, 1, mi, h, &routes[..1], &dev, &mut out));
                assert!(be.upload_moe(&gate, up, &down[..2], h, mi, act).is_none());
                let range = be.range_limit;
                be.range_limit = 1024;
                assert!(!be.moe(&x, 1, h, mi, &routes[..1], &dev, &mut out));
                assert!(be.upload_moe(&gate, up, &down, h, mi, act).is_none());
                be.range_limit = range;
                assert_eq!(out, vec![0.125; h]);
            }
        }
    }

    /// Each shader can be used with a push constant or a per-format pipeline. They
    /// must agree for both operations, including a GGUF with an appended IQ grid.
    #[test]
    fn gguf_specialization_matches_general_pipeline() {
        use crate::ggml::{GgmlType::*, GgufMatrix, random_blocks};
        for mut be in backends() {
            let mut seed = 47;
            let (n, k) = (128, 768);
            for kind in [Q4_K, Q6_K, Q8_0, IQ4_XS, IQ2_S, IQ3_S, MXFP4] {
                let bytes = random_blocks(kind, n * k / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &bytes, n, k).unwrap();
                let wr = WeightRef::Gguf(&m);
                let dev = be.upload(&wr, n, k).unwrap();
                for t in [1, 5, 64] {
                    let x = input(t, k, &mut seed);
                    let run = |be: &VulkanBackend| {
                        let mut y = vec![f32::NAN; n * t];
                        assert!(be.matmul(
                            &x,
                            t,
                            k,
                            &mut [Job {
                                w: wref(&wr),
                                dev: &dev,
                                n_out: n,
                                y: &mut y
                            }]
                        ));
                        assert!(y.iter().all(|v| v.is_finite()));
                        y.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                    };
                    be.specialize = false;
                    let expected = run(&be);
                    be.specialize = true;
                    assert_eq!(run(&be), expected, "{kind} t={t}");
                }
                // Both kernels have been requested. A driver can decline a
                // specialization, in which case its cached entry is None.
                assert!(be.specialized[kind as usize].iter().all(|p| p.get().is_some()));
            }
        }
    }

    #[test]
    fn packed_gguf_matches_host_dequantization() {
        use crate::ggml::{GgmlType::*, GgufMatrix, random_blocks};
        for mut be in backends() {
            let mut seed = 41;
            // Odd blocks per row and split weight buffers exercise the unaligned half words.
            let n = 128;
            for kind in [
                F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, IQ1_S, IQ1_M, IQ2_XXS,
                IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
            ] {
                let k = if kind.block_size() == 256 { 768 } else { 352 };
                let bytes = random_blocks(kind, n * k / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &bytes, n, k).unwrap();
                let mut dense = vec![0.; n * k];
                m.dequantize_rows(0, n, &mut dense);
                let mut forms = vec![m];
                if crate::ggml::can_interleave(kind, n, k) {
                    let repacked = forms[0].to_interleaved().unwrap();
                    assert!(repacked.x4);
                    forms.push(repacked);
                }
                for m in &forms {
                    let wr = WeightRef::Gguf(m);
                    let range = be.range_limit;
                    be.range_limit = (64 * m.row_bytes() + 16 + iq_grid(kind).len()) as u64;
                    let dev = be.upload(&wr, n, k).unwrap();
                    be.range_limit = range;
                    assert_eq!(dev.downcast_ref::<Arc<VkWeight>>().unwrap().chunks.len(), 2);
                    for t in [1, 5, 16] {
                        let x = input(t, k, &mut seed);
                        let mut y = vec![f32::NAN; t * n];
                        let mut jobs = [Job {
                            w: wref(&wr),
                            dev: &dev,
                            n_out: n,
                            y: &mut y,
                        }];
                        assert!(be.matmul(&x, t, k, &mut jobs));
                        let e = row_err(&y, &gemm_ref(&dense, n, k, &x, t), n);
                        assert!(e < 1e-5, "{kind} t={t} x4={}: {e}", m.x4);
                    }
                }
            }
            let raw = random_blocks(TQ1_0, n, &mut seed);
            let m = GgufMatrix::from_bytes(TQ1_0, &raw, n, 256).unwrap();
            assert!(be.upload(&WeightRef::Gguf(&m), n, 256).is_none());
            // A full tile fits by itself but not with its grid.
            be.range_limit = (TILE * IQ2_S.type_size() + 16) as u64;
            let raw = random_blocks(IQ2_S, n, &mut seed);
            let m = GgufMatrix::from_bytes(IQ2_S, &raw, n, 256).unwrap();
            assert!(be.upload(&WeightRef::Gguf(&m), n, 256).is_none());
        }
    }

    #[test]
    fn half_partial_tiles_in_split_and_combined_products() {
        use crate::ggml::{GgmlType::F16, GgufMatrix, random_blocks};
        for mut be in backends() {
            let mut seed = 109;
            for (n, k) in [(72, 40), (88, 80), (8, 24)] {
                let bytes = random_blocks(F16, n * k, &mut seed);
                let m = GgufMatrix::from_bytes(F16, &bytes, n, k).unwrap();
                let mut dense = vec![0.; n * k];
                m.dequantize_rows(0, n, &mut dense);
                let w = WeightRef::Gguf(&m);
                let range = be.range_limit;
                be.range_limit = (64 * m.row_bytes() + 16) as u64;
                let dev = be.upload(&w, n, k).unwrap();
                be.range_limit = range;
                for t in [1, 3, 16, 65] {
                    let x = input(t, k, &mut seed);
                    let mut a = vec![f32::NAN; t * n];
                    let mut b = a.clone();
                    let mut jobs = [
                        Job {
                            w: wref(&w),
                            dev: &dev,
                            n_out: n,
                            y: &mut a,
                        },
                        Job {
                            w: wref(&w),
                            dev: &dev,
                            n_out: n,
                            y: &mut b,
                        },
                    ];
                    assert!(be.matmul(&x, t, k, &mut jobs));
                    assert_eq!(a, b);
                    let err = row_err(&a, &gemm_ref(&dense, n, k, &x, t), n);
                    assert!(err < 1e-5, "{n} x {k}, {t} tokens: {err}");
                }
            }
        }
    }

    /// Dropping weights frees their memory: the allocation count returns to where it was.
    #[test]
    fn weights_free_their_memory() {
        for be in backends() {
            let mut seed = 8;
            let w = bf16(64 * 64, &mut seed);
            let x = input(16, 64, &mut seed);
            let mut y = vec![0f32; 16 * 64];
            // Once through, so the staging buffers exist.
            let dev = be.upload(&WeightRef::Bf16(&w), 64, 64).unwrap();
            assert!(be.matmul(
                &x,
                16,
                64,
                &mut [Job {
                    w: WeightRef::Bf16(&w),
                    dev: &dev,
                    n_out: 64,
                    y: &mut y
                }]
            ));
            drop(dev);
            let base = be.core.allocs.load(Ordering::Relaxed);
            let devs: Vec<_> = (0..50).map(|_| be.upload(&WeightRef::Bf16(&w), 64, 64).unwrap()).collect();
            assert_eq!(be.core.allocs.load(Ordering::Relaxed), base + 50);
            drop(devs);
            assert_eq!(be.core.allocs.load(Ordering::Relaxed), base);
        }
    }

    /// Both directions exceed the parallel copy threshold. The extra row
    /// leaves a partial chunk and padding between the two output regions.
    #[test]
    fn concurrent_staged_prompts_keep_their_partial_tiles() {
        for be in backends().into_iter().filter(|be| be.staged) {
            if crate::pool::threads() == 1 {
                crate::pool::configure(2);
            }
            let n = TILE;
            let t = COPY_MIN / n + 1;
            let diagonal = |scale: f32| {
                let mut w = vec![0u16; n * n];
                for i in 0..n {
                    w[i * n + i] = (scale.to_bits() >> 16) as u16;
                }
                w
            };
            let (a, b) = (diagonal(1.), diagonal(-1.));
            let da = be.upload(&WeightRef::Bf16(&a), n, n).unwrap();
            let db = be.upload(&WeightRef::Bf16(&b), n, n).unwrap();
            let run = |seed: u64| {
                let x = input(t, n, &mut (seed + 1));
                let (mut y, mut z) = (vec![0.; x.len()], vec![0.; x.len()]);
                let mut jobs = [
                    Job {
                        w: WeightRef::Bf16(&a),
                        dev: &da,
                        n_out: n,
                        y: &mut y,
                    },
                    Job {
                        w: WeightRef::Bf16(&b),
                        dev: &db,
                        n_out: n,
                        y: &mut z,
                    },
                ];
                assert!(be.matmul(&x, t, n, &mut jobs));
                assert!(x.iter().zip(y).zip(z).all(|((&x, y), z)| x == y && x == -z));
            };
            run(1);
            let allocated = be.core.allocs.load(Ordering::Relaxed);
            std::thread::scope(|s| {
                for seed in 2..5 {
                    let run = &run;
                    s.spawn(move || run(seed));
                }
            });
            assert_eq!(be.core.allocs.load(Ordering::Relaxed), allocated);
        }
    }

    /// Calls from several threads at once do not mix their inputs or results.
    #[test]
    fn concurrent_calls_do_not_mix() {
        for be in backends() {
            let (n_out, n_in, t) = (128, 256, 96);
            let mut seed = 9;
            let w = bf16(n_out * n_in, &mut seed);
            let dense = dense_bf(&w);
            let dev = be.upload(&WeightRef::Bf16(&w), n_out, n_in).unwrap();
            std::thread::scope(|s| {
                for th in 0..4u64 {
                    let (be, w, dev, dense) = (&be, &w, &dev, &dense);
                    s.spawn(move || {
                        let mut seed = 100 + th;
                        for _ in 0..8 {
                            let x = input(t, n_in, &mut seed);
                            let mut y = vec![0f32; t * n_out];
                            let mut jobs = [Job {
                                w: WeightRef::Bf16(w),
                                dev,
                                n_out,
                                y: &mut y,
                            }];
                            assert!(be.matmul(&x, t, n_in, &mut jobs));
                            assert!(row_err(&y, &gemm_ref(dense, n_out, n_in, &x, t), n_out) < 1e-4);
                        }
                    });
                }
            });
        }
    }
}
