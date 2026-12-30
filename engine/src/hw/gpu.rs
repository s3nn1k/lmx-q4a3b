use crate::os;
use ash::vk;
use std::ffi::CStr;

#[derive(Clone, Default)]
pub struct GpuInfo {
    pub index: usize,
    pub discrete: bool,
    pub vram_bytes: u64,
    pub vram_budget_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
}

impl GpuInfo {
    pub fn usable_vram_bytes(&self) -> u64 {
        let heap = self.vram_bytes;
        match (self.vram_budget_bytes, self.vram_used_bytes) {
            (Some(b), _) if b > 0 => b.min(heap),
            _ => heap.saturating_sub(1 << 30),
        }
    }
}

fn ver(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

pub struct Vk {
    _entry: ash::Entry,
    pub instance: ash::Instance,
}

impl Vk {
    pub fn new() -> Result<Self, String> {
        let gipa = os::vulkan_get_instance_proc_addr().ok_or(if cfg!(windows) { "Vulkan loader (vulkan-1.dll) not found — update your GPU driver" } else if cfg!(target_os = "macos") { "Vulkan (MoltenVK) not found — reinstall LocalMaxxer or run: brew install molten-vk" } else { "Vulkan loader (libvulkan.so.1) not found — install your distro's Vulkan driver (e.g. mesa-vulkan-drivers)" })?;
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: std::mem::transmute::<*mut std::ffi::c_void, vk::PFN_vkGetInstanceProcAddr>(gipa),
            })
        };
        let inst_ver = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        if inst_ver < vk::API_VERSION_1_1 {
            return Err(format!("Vulkan {} is too old (need 1.1+)", ver(inst_ver)));
        }
        let api = inst_ver.min(vk::API_VERSION_1_3);
        let app = vk::ApplicationInfo::default()
            .application_name(c"LocalMaxxer")
            .application_version(1)
            .engine_name(c"lmx-engine")
            .engine_version(1)
            .api_version(api);
        let port = [c"VK_KHR_portability_enumeration".as_ptr()];
        let mut ci = vk::InstanceCreateInfo::default().application_info(&app);
        let has_port = cfg!(target_os = "macos")
            && unsafe { entry.enumerate_instance_extension_properties(None) }
                .map(|v| v.iter().any(|e| e.extension_name_as_c_str().map(|n| n == c"VK_KHR_portability_enumeration").unwrap_or(false)))
                .unwrap_or(false);
        if has_port {
            ci = ci.enabled_extension_names(&port).flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance = unsafe { entry.create_instance(&ci, None) }.map_err(|e| format!("vkCreateInstance failed: {e}"))?;
        Ok(Vk { _entry: entry, instance })
    }

    pub fn devices(&self) -> Vec<vk::PhysicalDevice> {
        unsafe { self.instance.enumerate_physical_devices() }.unwrap_or_default()
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

pub fn probe_device(vkc: &Vk, pd: vk::PhysicalDevice, index: usize) -> GpuInfo {
    let inst = &vkc.instance;
    let props = unsafe { inst.get_physical_device_properties(pd) };
    let exts = unsafe { inst.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    let has_ext = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
    let memory_budget_ext = has_ext(c"VK_EXT_memory_budget");
    let mut g = GpuInfo {
        index,
        discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
        ..Default::default()
    };

    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mem = {
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default();
        if memory_budget_ext {
            mp2 = mp2.push_next(&mut budget);
        }
        unsafe { inst.get_physical_device_memory_properties2(pd, &mut mp2) };
        mp2.memory_properties
    };
    let mut vram_heap: Option<usize> = None;
    for i in 0..mem.memory_heap_count as usize {
        let h = mem.memory_heaps[i];
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && vram_heap.map(|j| h.size > mem.memory_heaps[j].size).unwrap_or(true) {
            vram_heap = Some(i);
        }
    }
    if let Some(h) = vram_heap {
        g.vram_bytes = mem.memory_heaps[h].size;
        if memory_budget_ext {
            g.vram_budget_bytes = Some(budget.heap_budget[h]);
            g.vram_used_bytes = Some(budget.heap_usage[h]);
        }
    }
    g
}

pub fn probe() -> Result<Vec<GpuInfo>, String> {
    let vkc = Vk::new()?;
    let mut gpus: Vec<GpuInfo> = vkc.devices().into_iter().enumerate().map(|(i, pd)| probe_device(&vkc, pd, i)).collect();
    gpus.sort_by(|a, b| b.discrete.cmp(&a.discrete).then(b.vram_bytes.cmp(&a.vram_bytes)));
    Ok(gpus)
}
