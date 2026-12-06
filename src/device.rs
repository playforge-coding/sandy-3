//! Bringing the GPU up: what the simulation computes on, and what the
//! renderer draws with.
//!
//! The kernels in [`crate::kernels`] are written with CubeCL and name no
//! runtime, so which one runs them is settled here, once, when the game
//! starts: the first of those this build links that has hardware to run on,
//! in the order [`best`] tries them. A plain build links wgpu alone; the
//! others are Cargo features, since each wants its own toolchain on the
//! machine that builds it (see the README).
//!
//! wgpu is not the lowest common denominator it sounds like. CubeCL's wgpu
//! runtime compiles a kernel with the compiler that suits the graphics API it
//! came up on, Metal's shading language on a Mac and SPIR-V on Vulkan, with
//! WGSL as the fallback everywhere else, and it is the one runtime whose
//! buffers the renderer can read where they lie. So when it is the one
//! chosen, the renderer draws with the very device the simulation computes
//! on and the world never leaves the GPU. Any other runtime keeps the world
//! in memory of its own, and the renderer has a device to itself and is
//! handed a copy each frame (see [`crate::gpu::Renderer`]).
//!
//! `SANDY_COMPUTE` names a runtime to use instead of the one that would be
//! picked: `wgpu`, `cuda`, `rocm`, `metal` or `cpu`.
//!
//! CubeCL keeps its devices for the life of the process, so there is one
//! [`Gpu`] for the life of the process too, made the first time it is asked
//! for. The window, a headless script and every test all share it.

use std::sync::OnceLock;

use cubecl::client::Client;
use cubecl::device::{DeviceUnavailable, MetalDevice, WgpuDeviceKind};

/// The environment variable that names the runtime to compute on.
const COMPUTE_VAR: &str = "SANDY_COMPUTE";

/// The GPU, as both halves of the game see it.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    /// The device the renderer draws with.
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The device the simulation computes on.
    compute: cubecl::Device,
    /// Whether those are one and the same, so the renderer can read the
    /// simulation's buffers where they lie.
    shared: bool,
}

static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();

impl Gpu {
    /// The GPU, brought up the first time this is called. An error says why
    /// it could not be, and is the same error every time after.
    pub fn get() -> Result<&'static Gpu, String> {
        GPU.get_or_init(Gpu::open).as_ref().map_err(Clone::clone)
    }

    fn open() -> Result<Gpu, String> {
        let compute = match std::env::var(COMPUTE_VAR) {
            Ok(name) => named(&name)?,
            Err(_) => best()?,
        };
        let gpu = match &compute {
            cubecl::Device::Wgpu(device) => {
                // CubeCL opens the device, since it knows what the compiler
                // it is going to use needs switched on, and the renderer
                // takes it from there.
                let setup = cubecl::wgpu::try_init_setup::<cubecl::wgpu::AutoGraphicsApi>(
                    device,
                    cubecl::wgpu::RuntimeOptions::default(),
                )
                .map_err(|err| {
                    format!(
                        "no GPU to run on: {err}. This needs a GPU with compute shaders, so \
                         Vulkan, Metal or D3D12"
                    )
                })?;
                Gpu {
                    instance: setup.instance,
                    adapter: setup.adapter,
                    device: setup.device,
                    queue: setup.queue,
                    compute,
                    shared: true,
                }
            }
            _ => {
                let (instance, adapter, device, queue) = graphics()?;
                Gpu {
                    instance,
                    adapter,
                    device,
                    queue,
                    compute,
                    shared: false,
                }
            }
        };
        let info = gpu.adapter.get_info();
        log::info!(
            "simulating with {} and drawing on {} ({:?})",
            gpu.client().name(),
            info.name,
            info.backend
        );
        Ok(gpu)
    }

    /// A client of the runtime the simulation computes on.
    pub fn client(&self) -> Client {
        self.compute.client()
    }

    /// Whether the simulation computes on the device the renderer draws
    /// with.
    pub fn shared(&self) -> bool {
        self.shared
    }
}

/// The device to compute on when nobody has said: the first runtime, best
/// first, that this build links and this machine has hardware for.
///
/// A vendor's own runtime comes first on a card that has one, since a build
/// only links CUDA or ROCm because somebody asked it to. wgpu comes next and
/// ahead of Metal's own runtime: measured on an M4 the two run a tick at the
/// same speed, both being Metal underneath, and only wgpu spares the renderer
/// its copy of the world each frame. The CPU is the last resort.
fn best() -> Result<cubecl::Device, String> {
    cubecl::Device::cuda(0)
        .or_else(|_| cubecl::Device::rocm(0))
        .or_else(|_| cubecl::Device::wgpu(WgpuDeviceKind::default()))
        .or_else(|_| cubecl::Device::metal(MetalDevice::default()))
        .or_else(|_| cubecl::Device::cpu())
        .map_err(|_| {
            "no GPU to run on. This needs a GPU with compute shaders, so Vulkan, Metal or D3D12"
                .to_string()
        })
}

/// The device of the runtime `name` names, or why there is none.
fn named(name: &str) -> Result<cubecl::Device, String> {
    let name = name.to_ascii_lowercase();
    let device = match name.as_str() {
        "wgpu" => cubecl::Device::wgpu(WgpuDeviceKind::default()),
        "cuda" => cubecl::Device::cuda(0),
        "rocm" => cubecl::Device::rocm(0),
        "metal" => cubecl::Device::metal(MetalDevice::default()),
        "cpu" => cubecl::Device::cpu(),
        other => {
            return Err(format!(
                "{COMPUTE_VAR} is '{other}', which is not one of wgpu, cuda, rocm, metal or cpu"
            ));
        }
    };
    device.map_err(|err| match err {
        // The runtimes are named after the Cargo features that build them in.
        DeviceUnavailable::NotLinked(_) => format!(
            "{COMPUTE_VAR} asks for {name}, but this build was made without it. Build with \
             `--features {name}`"
        ),
        DeviceUnavailable::NoSuchDevice { .. } => format!(
            "{COMPUTE_VAR} asks for {name}, but there is nothing on this machine for it to run on"
        ),
    })
}

/// A wgpu device for the renderer alone, for when the simulation computes
/// somewhere the renderer cannot reach.
fn graphics() -> Result<(wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|err| format!("no GPU to draw with: {err}"))?;
    // The default limits, bar one: the iOS simulator's Metal offers fifteen
    // inter-stage shader variables to the default's sixteen, and the shaders
    // here use two, so asking for what the adapter has is no loss.
    let mut limits = wgpu::Limits::default();
    limits.max_inter_stage_shader_variables = limits
        .max_inter_stage_shader_variables
        .min(adapter.limits().max_inter_stage_shader_variables);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("sandy device"),
        required_limits: limits,
        ..Default::default()
    }))
    .map_err(|err| format!("could not open the GPU: {err}"))?;
    Ok((instance, adapter, device, queue))
}
