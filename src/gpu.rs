//! The drawing: the surface, and the per-frame draw.
//!
//! The simulation in [`crate::sim`] owns the world as a GPU buffer and never
//! hands it back. A frame is four fullscreen passes: draw the world from that
//! buffer into an offscreen image, pull the glowing pixels out of it and blur
//! them twice, then put the two together on the window with the control panel
//! over the top.
//!
//! Where the scene pass finds the world depends on what the simulation is
//! computing on (see [`crate::device`]). When that is wgpu, the renderer is on
//! the same device and binds the simulation's own buffers, so there is nothing
//! to upload. On any other runtime the world is in memory wgpu cannot reach,
//! and the renderer keeps buffers of its own that the world is copied into
//! before each draw.
//!
//! The first three passes need no window, and nor does the capture below, so
//! they live in [`Renderer`] on their own. [`State`] is the rest: the surface,
//! the composite onto it, and the panel. A headless script (see
//! [`crate::headless`]) has a [`Renderer`] and no [`State`], which is how it
//! takes a screenshot that looks exactly as the window would.
//!
//! The glow buffers stay at the grid's resolution. They are small, and a halo is
//! soft anyway, so only the surface is reconfigured when the window changes size.
//!
//! The composite is told which rectangle of the scene to fit to its target,
//! which is how the window zooms (see [`crate::view`]): the scene is drawn
//! once at the grid's resolution whatever the zoom, and the window shows a
//! piece of it. A capture is always given the whole scene.
//!
//! A frame that is wanted for a screenshot or a recording gets a fifth pass:
//! the composite drawn again, at half the grid's resolution and without the
//! panel, into an image that is then copied out to a buffer the CPU can map. The
//! mapping is left to complete on its own and collected by
//! [`Renderer::take_frames`] a frame or two later, so a recording does not
//! hold the frame up waiting on the GPU. A script wants its screenshot in hand
//! before it carries on, so [`Renderer::frame_now`] does the same and waits.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use cubecl::client::Client;
use winit::window::Window;

use crate::capture::Frame;
use crate::device::Gpu;
use crate::materials::Registry;
use crate::sim::{Field, Fields, Grid, Simulation};
use crate::view::View;

/// The server behind a client of CubeCL's wgpu runtime, which is what a
/// buffer of the simulation's is asked of to get the wgpu buffer under it.
type WgpuServer = cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>;

/// How far the glow spreads, in grid cells per blur tap. Larger is a wider halo.
const GLOW_SPREAD: f32 = 1.5;

/// The size of a captured frame: half the grid each way. A screenshot or a
/// recording at the desktop grid's own resolution would be four and a half
/// million pixels a frame, which is more than a window shows and more than
/// the encoders can keep up with at sixty frames a second, so the composite
/// is drawn into a smaller image and the scene sampler averages each
/// two-by-two block of cells into a pixel on the way.
pub fn capture_size(grid: Grid) -> (u32, u32) {
    (grid.width.div_ceil(2), grid.height.div_ceil(2))
}

/// Bytes per row of a captured frame `width` pixels across in its staging
/// buffer: four per pixel, rounded up to the alignment a texture-to-buffer
/// copy demands.
fn capture_row_bytes(width: u32) -> u32 {
    (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

/// The format the offscreen images are drawn in. sRGB whatever the window
/// turns out to be, so the blur adds light rather than adding byte values.
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// A captured frame on its way back: the buffer the GPU is copying it into,
/// and where the mapping says when it is ready to read.
struct Readback {
    buffer: wgpu::Buffer,
    mapped: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// How long [`Renderer::frame_now`] waits to hear that a frame it has already
/// waited on the GPU for is ready to read, and how often it polls the device
/// while it does. The word normally comes at once; the wait is for when
/// another thread has it in hand.
const READBACK_WAIT: Duration = Duration::from_secs(5);
const READBACK_POLL: Duration = Duration::from_millis(1);

/// How fast the world runs, in ticks per second.
///
/// The simulation is a cellular automaton, so its speed is simply how often it
/// is stepped. Keeping that separate from the frame rate (see [`State::ticks_due`])
/// is what makes the world run at the same pace on a 60 Hz monitor and a 144 Hz
/// one; a fast display just draws the same grid more than once between ticks.
pub const TICKS_PER_SECOND: f64 = 60.0;

/// Real seconds one tick stands for.
pub const TICK_DT: f64 = 1.0 / TICKS_PER_SECOND;

/// The most real time a single frame may put into the tick accumulator. Without
/// it, one long stall would bank a huge backlog and the next frame would try to
/// run all of it at once. Dropping the missed time instead is the usual answer.
const MAX_FRAME_TIME: f64 = 0.25;

/// The world as the scene pass reads it: the simulation's buffers, and how
/// they get in front of the shader.
struct World {
    /// The client the simulation computes through.
    client: Client,
    /// The simulation's buffers. Held even when they are bound where they
    /// lie, so CubeCL keeps them for as long as the bind group points at them.
    fields: Fields,
    /// The renderer's own copies of those buffers, in the order
    /// [`World::each`] gives them, when the simulation computes somewhere
    /// wgpu cannot read. `None` when the two share a device.
    mirrors: Option<[wgpu::Buffer; 4]>,
}

impl World {
    /// The buffers the scene pass reads, in the order of its bindings bar
    /// the uniform: the cells, the material table, the wind and the tint.
    fn each(fields: &Fields) -> [&Field; 4] {
        [&fields.cells, &fields.props, &fields.wind, &fields.tint]
    }

    /// Get the world as it is now in front of the scene pass, ahead of a
    /// frame that draws it.
    ///
    /// On a shared device that only means handing the GPU the ticks CubeCL
    /// has queued, so they are ahead of the frame in its queue. Otherwise the
    /// world is read back and written into the mirrors, which waits for the
    /// simulation to catch up; that is the price of computing on something
    /// the renderer cannot see into.
    fn sync(&self, queue: &wgpu::Queue) {
        let Some(mirrors) = &self.mirrors else {
            if let Err(err) = self.client.flush() {
                log::error!("could not hand the simulation's work to the GPU: {err}");
            }
            return;
        };
        for (field, mirror) in Self::each(&self.fields).into_iter().zip(mirrors) {
            match self.client.read_one(field.handle().clone()) {
                Ok(bytes) => queue.write_buffer(mirror, 0, &bytes),
                Err(err) => log::error!("could not copy the world out to draw it: {err}"),
            }
        }
    }
}

/// The offscreen half of the drawing: the world lit and bloomed at the grid's
/// own resolution, and the copy of that picture out to main memory. Nothing
/// here touches a window, so a headless run has one of these and nothing else.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,

    /// Where the scene pass reads the world from.
    world: World,

    /// The scene shader's uniform: the grid's shape, and whether to colour
    /// the world by temperature.
    scene_world: wgpu::Buffer,

    pipeline_scene: wgpu::RenderPipeline,
    pipeline_blur_h: wgpu::RenderPipeline,
    pipeline_blur_v: wgpu::RenderPipeline,
    pipeline_capture: wgpu::RenderPipeline,

    bg_scene: wgpu::BindGroup,
    bg_blur_h: wgpu::BindGroup,
    bg_blur_h_step: wgpu::BindGroup,
    bg_blur_v: wgpu::BindGroup,
    bg_blur_v_step: wgpu::BindGroup,
    bg_composite: wgpu::BindGroup,
    /// The whole scene as the composite's viewport, which is what a capture
    /// is always drawn with.
    bg_whole: wgpu::BindGroup,

    /// What a composite pipeline needs, kept so [`State`] can build the one
    /// that draws onto its window in whatever format the surface turns out
    /// to be, and the viewport it draws with.
    bloom_shader: wgpu::ShaderModule,
    composite_layout: wgpu::PipelineLayout,
    bgl_viewport: wgpu::BindGroupLayout,

    scene_view: wgpu::TextureView,
    glow_a_view: wgpu::TextureView,
    glow_b_view: wgpu::TextureView,

    /// The capture image: the composite again, at half the grid's resolution,
    /// in a plain format whose bytes are the sRGB values a file wants.
    capture_texture: wgpu::Texture,
    capture_view: wgpu::TextureView,
    /// Its size, and the padded width of a row of it in a staging buffer.
    capture_size: (u32, u32),
    capture_row_bytes: u32,
    /// Captured frames the GPU is still copying out, oldest first, and the
    /// staging buffers that have been read and can be used again.
    readbacks: VecDeque<Readback>,
    spare_staging: Vec<wgpu::Buffer>,
}

pub struct State {
    window: Arc<Window>,
    /// Kept so the surface can be made again after Android takes the
    /// window away; see [`State::suspend`].
    instance: wgpu::Instance,
    /// The surface, while there is a window to draw on. On a desktop that is
    /// always; on Android the window goes away when the app is sent to the
    /// background and comes back when it returns, and the surface with it.
    surface: Option<wgpu::Surface<'static>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    /// Scene plus glow, onto the window.
    pipeline_composite: wgpu::RenderPipeline,
    /// The rectangle of the scene the window shows, written afresh each
    /// frame from the [`View`] the panel and the input share.
    viewport_buffer: wgpu::Buffer,
    bg_viewport: wgpu::BindGroup,

    /// egui's wgpu backend, which turns the tessellated panel into draw calls
    /// layered over the finished scene.
    egui_renderer: egui_wgpu::Renderer,

    /// When [`State::ticks_due`] last ran, and the leftover real time it could not
    /// spend on a whole tick. Between them they decouple the world's speed from
    /// the frame rate.
    last_update: Instant,
    tick_accumulator: f64,

    pub sim: Simulation,
    pub renderer: Renderer,
}

/// Pack the sixteen-byte blur uniform: a per-tap UV offset, padded out to a
/// `vec4` because that is what a uniform has to be aligned to.
fn blur_step_bytes(step_x: f32, step_y: f32) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0..4].copy_from_slice(&step_x.to_le_bytes());
    bytes[4..8].copy_from_slice(&step_y.to_le_bytes());
    bytes
}

/// A viewport uniform holding what `view` looks at, and a bind group for it
/// in `layout`, the composite's group one.
fn viewport_binding(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    view: &View,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("viewport"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&view.uniform()));
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("viewport"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    (buffer, bind_group)
}

/// A pipeline that draws one fullscreen triangle with `fs_entry` into a
/// `target` of the given format. Every pass here is one of these; they differ
/// only in their shader, entry point and target.
fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    fs_entry: &str,
    target: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: target,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// One fullscreen pass into `target`. Group one is optional; only the blurs
/// have anything to put there.
fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg0: &wgpu::BindGroup,
    bg1: Option<&wgpu::BindGroup>,
) {
    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    rp.set_pipeline(pipeline);
    rp.set_bind_group(0, bg0, &[]);
    if let Some(bg1) = bg1 {
        rp.set_bind_group(1, bg1, &[]);
    }
    rp.draw(0..3, 0..1);
}

impl Renderer {
    /// The offscreen passes over `sim`'s buffers. The bind groups hold those
    /// buffers, or the copies of them, and the simulation never replaces
    /// them, so this is built once.
    pub fn new(gpu: &Gpu, sim: &Simulation) -> Self {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let grid = sim.grid();
        let (capture_w, capture_h) = capture_size(grid);

        // ---- Offscreen targets, all at the grid's own resolution ----
        let offscreen = |label: &str| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: grid.width,
                        height: grid.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: OFFSCREEN_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let scene_view = offscreen("scene");
        let glow_a_view = offscreen("glow a");
        let glow_b_view = offscreen("glow b");

        // The capture image is half the size and not sRGB, so that what is
        // copied out of it is exactly what the composite wrote, and it can be
        // copied out at all.
        let capture_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d {
                width: capture_w,
                height: capture_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let capture_view = capture_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Nearest for the glow mask so it stays exact; linear for the glow
        // buffers so the halo scales up smoothly. The scene itself is nearest
        // when it is blown up, so a grain stays a crisp square, and linear
        // when it is shrunk, since the grid has more cells across than most
        // windows have pixels and dropping every fourth column would make
        // falling sand shimmer.
        let sampler = |label: &str, mag, min| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: mag,
                min_filter: min,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        };
        let nearest = sampler(
            "nearest",
            wgpu::FilterMode::Nearest,
            wgpu::FilterMode::Nearest,
        );
        let linear = sampler("linear", wgpu::FilterMode::Linear, wgpu::FilterMode::Linear);
        let scene = sampler("scene", wgpu::FilterMode::Nearest, wgpu::FilterMode::Linear);

        // ---- Uniforms ----
        // The grid's shape and the wind grid's, which never change, then
        // what the scene is coloured by, which `set_heat_view` rewrites.
        let scene_world = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene world"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (wind_w, wind_h) = grid.wind();
        queue.write_buffer(
            &scene_world,
            0,
            bytemuck::cast_slice(&[grid.width, grid.height, wind_w, wind_h, 0, 0, 0, 0]),
        );

        let blur_uniform = |label: &str, x: f32, y: f32| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, &blur_step_bytes(x, y));
            buffer
        };
        let blur_h_buf = blur_uniform("blur h step", GLOW_SPREAD / grid.width as f32, 0.0);
        let blur_v_buf = blur_uniform("blur v step", 0.0, GLOW_SPREAD / grid.height as f32);

        // ---- Bind group layouts ----
        let storage_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let bgl_scene = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                uniform_entry(2),
                storage_entry(3),
                storage_entry(4),
            ],
        });
        let bgl_in = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur input bgl"),
            entries: &[texture_entry(0), sampler_entry(1)],
        });
        let bgl_step = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur step bgl"),
            entries: &[uniform_entry(0)],
        });
        let bgl_composite = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite bgl"),
            entries: &[
                texture_entry(0),
                sampler_entry(1),
                texture_entry(2),
                sampler_entry(3),
            ],
        });
        let bgl_viewport = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewport bgl"),
            entries: &[uniform_entry(0)],
        });

        // ---- Bind groups ----
        // The world's four buffers go in around the uniform, at bindings 0,
        // 1, 3 and 4.
        let scene_bind = |world: [wgpu::BindingResource; 4]| {
            let [cells, props, wind, tint] = world;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene"),
                layout: &bgl_scene,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cells,
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: props,
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scene_world.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wind,
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: tint,
                    },
                ],
            })
        };
        let client = sim.client().clone();
        let fields = sim.fields();
        let (bg_scene, mirrors) = if gpu.shared() {
            // The simulation's buffers are wgpu buffers on this very device,
            // so the scene pass reads them where they lie.
            let buffers = World::each(&fields).map(|field| {
                client
                    .get_resource::<WgpuServer>(field.handle().clone())
                    .expect("a buffer of the simulation's is a wgpu buffer on a shared device")
            });
            let bind_group = scene_bind(
                buffers
                    .each_ref()
                    .map(|buffer| buffer.resource().as_wgpu_bind_resource()),
            );
            (bind_group, None)
        } else {
            let mirrors = World::each(&fields).map(|field| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("world mirror"),
                    size: field.bytes(),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            let bind_group =
                scene_bind(mirrors.each_ref().map(|buffer| buffer.as_entire_binding()));
            (bind_group, Some(mirrors))
        };
        let world = World {
            client,
            fields,
            mirrors,
        };
        let image_bind = |label: &str, view: &wgpu::TextureView, samp: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl_in,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(samp),
                    },
                ],
            })
        };
        let bg_blur_h = image_bind("blur h input", &scene_view, &nearest);
        let bg_blur_v = image_bind("blur v input", &glow_a_view, &linear);

        let step_bind = |label: &str, buffer: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl_step,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            })
        };
        let bg_blur_h_step = step_bind("blur h step", &blur_h_buf);
        let bg_blur_v_step = step_bind("blur v step", &blur_v_buf);

        let bg_composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite"),
            layout: &bgl_composite,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&scene),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&glow_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&linear),
                },
            ],
        });

        // ---- Pipelines ----
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bloom.wgsl").into()),
        });

        let pipeline_layout = |label: &str, layouts: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                immediate_size: 0,
            })
        };
        let scene_layout = pipeline_layout("scene layout", &[Some(&bgl_scene)]);
        let blur_layout = pipeline_layout("blur layout", &[Some(&bgl_in), Some(&bgl_step)]);
        let composite_layout = pipeline_layout(
            "composite layout",
            &[Some(&bgl_composite), Some(&bgl_viewport)],
        );

        // The viewport a capture is drawn with: the whole scene, for good.
        let (_, bg_whole) = viewport_binding(device, queue, &bgl_viewport, &View::default());

        let pipeline_scene = fullscreen_pipeline(
            device,
            "scene",
            &scene_shader,
            &scene_layout,
            "fs_scene",
            OFFSCREEN_FORMAT,
        );
        let pipeline_blur_h = fullscreen_pipeline(
            device,
            "blur h",
            &bloom_shader,
            &blur_layout,
            "fs_blur_h",
            OFFSCREEN_FORMAT,
        );
        let pipeline_blur_v = fullscreen_pipeline(
            device,
            "blur v",
            &bloom_shader,
            &blur_layout,
            "fs_blur_v",
            OFFSCREEN_FORMAT,
        );
        // The capture is the composite into a plain, non-sRGB image, so it
        // always takes the entry point that encodes by hand, whatever a
        // window would do.
        let pipeline_capture = fullscreen_pipeline(
            device,
            "capture",
            &bloom_shader,
            &composite_layout,
            "fs_composite",
            wgpu::TextureFormat::Rgba8Unorm,
        );

        Renderer {
            device: device.clone(),
            queue: queue.clone(),
            world,
            scene_world,
            pipeline_scene,
            pipeline_blur_h,
            pipeline_blur_v,
            pipeline_capture,
            bg_scene,
            bg_blur_h,
            bg_blur_h_step,
            bg_blur_v,
            bg_blur_v_step,
            bg_composite,
            bg_whole,
            bloom_shader,
            composite_layout,
            bgl_viewport,
            scene_view,
            glow_a_view,
            glow_b_view,
            capture_texture,
            capture_view,
            capture_size: (capture_w, capture_h),
            capture_row_bytes: capture_row_bytes(capture_w),
            readbacks: VecDeque::new(),
            spare_staging: Vec::new(),
        }
    }

    /// A pipeline that puts the scene and its glow onto a window in `format`.
    /// The composite has to end up in whatever space the window is in, and
    /// only one of the two needs the encoding done by hand, so the choice is
    /// which entry point to build the pipeline from (see `bloom.wgsl`).
    pub fn window_pipeline(&self, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        let entry = if format.is_srgb() {
            "fs_composite_linear"
        } else {
            "fs_composite"
        };
        fullscreen_pipeline(
            &self.device,
            "composite",
            &self.bloom_shader,
            &self.composite_layout,
            entry,
            format,
        )
    }

    /// Colour the world by temperature rather than by material from the
    /// next [`Renderer::draw`] on, or go back to the materials.
    pub fn set_heat_view(&self, on: bool) {
        self.queue.write_buffer(
            &self.scene_world,
            16,
            bytemuck::cast_slice(&[u32::from(on), 0, 0, 0]),
        );
    }

    /// The world, lit: draw it straight out of the simulation's buffer, pull
    /// out the glowing pixels and blur them sideways, then up and down.
    ///
    /// The ticks run so far are made sure of first, so the frame `encoder`
    /// ends up in draws the world as it is now and not as it was a few
    /// ticks ago.
    pub fn draw(&self, encoder: &mut wgpu::CommandEncoder) {
        self.world.sync(&self.queue);
        fullscreen_pass(
            encoder,
            "scene pass",
            &self.scene_view,
            &self.pipeline_scene,
            &self.bg_scene,
            None,
        );
        fullscreen_pass(
            encoder,
            "blur h pass",
            &self.glow_a_view,
            &self.pipeline_blur_h,
            &self.bg_blur_h,
            Some(&self.bg_blur_h_step),
        );
        fullscreen_pass(
            encoder,
            "blur v pass",
            &self.glow_b_view,
            &self.pipeline_blur_v,
            &self.bg_blur_v,
            Some(&self.bg_blur_v_step),
        );
    }

    /// A viewport uniform for a composite onto a window, and the bind group
    /// that puts it in the composite's group one. It starts out as `view`,
    /// and is rewritten with [`Renderer::set_viewport`].
    pub fn viewport_binding(&self, view: &View) -> (wgpu::Buffer, wgpu::BindGroup) {
        viewport_binding(&self.device, &self.queue, &self.bgl_viewport, view)
    }

    /// Point a viewport from [`Renderer::viewport_binding`] at what `view`
    /// is looking at.
    pub fn set_viewport(&self, buffer: &wgpu::Buffer, view: &View) {
        self.queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(&view.uniform()));
    }

    /// Scene plus glow, onto `target`, with a pipeline from
    /// [`Renderer::window_pipeline`] and the piece of the scene that
    /// `viewport`, from [`Renderer::viewport_binding`], says to show.
    /// Follows [`Renderer::draw`].
    pub fn composite(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        target: &wgpu::TextureView,
        viewport: &wgpu::BindGroup,
    ) {
        fullscreen_pass(
            encoder,
            "composite pass",
            target,
            pipeline,
            &self.bg_composite,
            Some(viewport),
        );
    }

    /// The composite again into the capture image, and from there into a
    /// staging buffer, which is handed back. Follows [`Renderer::draw`]. Once
    /// the encoder is submitted the buffer goes to [`Renderer::queue_readback`]
    /// to be collected later, or is read there and then. A capture is the
    /// whole world, however far in the window is zoomed.
    pub fn capture(&mut self, encoder: &mut wgpu::CommandEncoder) -> wgpu::Buffer {
        fullscreen_pass(
            encoder,
            "capture pass",
            &self.capture_view,
            &self.pipeline_capture,
            &self.bg_composite,
            Some(&self.bg_whole),
        );
        let (capture_w, capture_h) = self.capture_size;
        let buffer = self.spare_staging.pop().unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("capture staging"),
                size: (self.capture_row_bytes * capture_h) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.capture_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.capture_row_bytes),
                    rows_per_image: Some(capture_h),
                },
            },
            wgpu::Extent3d {
                width: capture_w,
                height: capture_h,
                depth_or_array_layers: 1,
            },
        );
        buffer
    }

    /// Ask for a staging buffer from [`Renderer::capture`] to be mapped once
    /// the copy into it is done, and keep it until [`Renderer::take_frames`]
    /// finds it ready. The callback only drops a note in the channel; the
    /// reading is done on the main thread.
    pub fn queue_readback(&mut self, buffer: wgpu::Buffer) {
        let (tx, mapped) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        self.readbacks.push_back(Readback { buffer, mapped });
    }

    /// The captured frames that have finished copying out, oldest first, in
    /// the order they were asked for. Nothing waits: a frame the GPU has not
    /// finished with yet is left for next time.
    pub fn take_frames(&mut self) -> Vec<Frame> {
        if self.readbacks.is_empty() {
            return Vec::new();
        }
        // Give the mapping callbacks a chance to run, without blocking.
        let _ = self.device.poll(wgpu::PollType::Poll);

        let mut frames = Vec::new();
        while let Some(front) = self.readbacks.front() {
            let result = match front.mapped.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => break,
                // The callback was dropped without running, which means the
                // device is gone. Nothing more will come of this one.
                Err(mpsc::TryRecvError::Disconnected) => Err(wgpu::BufferAsyncError),
            };
            let Readback { buffer, .. } = self.readbacks.pop_front().expect("just peeked");
            match result {
                Ok(()) => {
                    match buffer.slice(..).get_mapped_range() {
                        Ok(data) => frames.push(self.frame_from(&data)),
                        Err(err) => log::error!("could not read a captured frame back: {err}"),
                    }
                    buffer.unmap();
                    self.spare_staging.push(buffer);
                }
                Err(err) => log::error!("could not read a captured frame back: {err}"),
            }
        }
        frames
    }

    /// Draw the world as it is now and bring the picture back, waiting for
    /// the GPU. A frame wants nothing of the sort, but a script that has
    /// asked for a screenshot wants the file before it carries on.
    pub fn frame_now(&mut self) -> Result<Frame, String> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame now"),
            });
        self.draw(&mut encoder);
        let buffer = self.capture(&mut encoder);
        self.queue.submit([encoder.finish()]);

        let (tx, mapped) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| format!("waiting for the GPU: {err}"))?;
        // The device is shared with the simulation, and whichever thread
        // polls it runs the callbacks that have come due, this one's among
        // them. So the copy being done does not mean the note is in the
        // channel yet: another thread may be about to drop it there. The
        // note is waited for, and the device polled again in between in
        // case the callback is this thread's to run after all.
        let deadline = Instant::now() + READBACK_WAIT;
        let result = loop {
            match mapped.recv_timeout(READBACK_POLL) {
                Ok(result) => break result,
                Err(mpsc::RecvTimeoutError::Timeout) if Instant::now() < deadline => {
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(_) => return Err("the GPU never said the frame was ready".to_string()),
            }
        };
        result.map_err(|err| format!("could not read the frame back: {err}"))?;
        let frame = {
            let data = buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|err| format!("could not read the frame back: {err}"))?;
            self.frame_from(&data)
        };
        buffer.unmap();
        self.spare_staging.push(buffer);
        Ok(frame)
    }

    fn frame_from(&self, data: &[u8]) -> Frame {
        let (width, height) = self.capture_size;
        Frame::from_padded_rgba(data, width, height, self.capture_row_bytes as usize)
    }
}

impl State {
    /// Bring up the GPU and build a world of `grid` cells that knows the
    /// materials in `registry`. Later changes to the registry go through
    /// [`Simulation::set_tables`].
    pub fn new(window: Arc<Window>, registry: &Registry, grid: Grid) -> State {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let gpu = Gpu::get().unwrap_or_else(|err| panic!("{err}"));
        let (instance, device, queue) =
            (gpu.instance.clone(), gpu.device.clone(), gpu.queue.clone());

        // An `Arc<Window>` gives a 'static surface that keeps the window alive.
        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");
        // The GPU was picked before there was a window to ask about, so make
        // sure it is one that can draw on this one.
        assert!(
            gpu.adapter.is_surface_supported(&surface),
            "the GPU the game came up on, {}, cannot draw to this window",
            gpu.adapter.get_info().name
        );

        let caps = surface.get_capabilities(&gpu.adapter);
        // Prefer a surface in gamma space, which is the one egui asks for and
        // warns about not getting. The offscreen images the renderer draws
        // through are sRGB whatever the window turns out to be, so the blur
        // still adds light rather than adding byte values; the composite is
        // what puts the result back into the space the window wants (see
        // `bloom.wgsl`).
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            // Plain sRGB, standard dynamic range: the space the composite pass
            // already writes into. `Auto` picks exactly that for these formats.
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo, // vsync, supported everywhere
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let sim = Simulation::new(gpu, registry, grid);
        let renderer = Renderer::new(gpu, &sim);
        let pipeline_composite = renderer.window_pipeline(config.format);
        let (viewport_buffer, bg_viewport) = renderer.viewport_binding(&View::default());

        // egui paints into the surface format, in its own pass after the
        // composite. The defaults suit it: no MSAA, no depth, feathered edges.
        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            config.format,
            egui_wgpu::RendererOptions::default(),
        );

        State {
            window,
            instance,
            surface: Some(surface),
            device,
            queue,
            config,
            pipeline_composite,
            viewport_buffer,
            bg_viewport,
            egui_renderer,
            last_update: Instant::now(),
            tick_accumulator: 0.0,
            sim,
            renderer,
        }
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    /// A cloned handle to the window, for callers that need to hold it past a
    /// borrow of `self`.
    pub fn window_arc(&self) -> Arc<Window> {
        self.window.clone()
    }

    /// The device's largest 2D texture, which egui clamps its font atlas to.
    pub fn max_texture_side(&self) -> usize {
        self.device.limits().max_texture_dimension_2d as usize
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let max = self.device.limits().max_texture_dimension_2d;
        self.config.width = width.min(max);
        self.config.height = height.min(max);
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.config);
        }
    }

    /// Let go of the surface: the window is about to go away, as it does on
    /// Android when the app is sent to the background. The world and the
    /// device stay, so nothing is lost; there is just nothing to draw on
    /// until [`State::resume`].
    pub fn suspend(&mut self) {
        self.surface = None;
    }

    /// Make a surface on the window again, once it is back. The window is
    /// asked its size afresh, since it may have been rotated in the meantime.
    pub fn resume(&mut self) {
        if self.surface.is_some() {
            return;
        }
        let surface = self
            .instance
            .create_surface(self.window.clone())
            .expect("create surface");
        let size = self.window.inner_size();
        self.config.width = size.width.max(1);
        self.config.height = size.height.max(1);
        surface.configure(&self.device, &self.config);
        self.surface = Some(surface);
        // The frame clock is started again too, or the time spent away would
        // be spent as a burst of catch-up ticks.
        self.last_update = Instant::now();
    }

    /// The size of the window, in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Map a cursor position in window pixels to a grid cell, through what
    /// `view` has in the window.
    pub fn cursor_to_grid(&self, pos: (f64, f64), view: &View) -> (i32, i32) {
        view.cell(pos, self.size(), (self.sim.width, self.sim.height))
    }

    /// How many ticks the world should advance by this frame, for however
    /// much real time has gone by, scaled by `rate`. The caller runs them,
    /// since a tick is the plugins' events as well as the world (see
    /// [`crate::plugins::Plugins::step`]).
    ///
    /// This is asked once per displayed frame, but the world moves on a fixed
    /// step: elapsed time is banked and spent a whole [`TICK_DT`] at a time.
    /// So at a rate of one it always comes to [`TICKS_PER_SECOND`] ticks per
    /// second of wall clock whatever the display is doing, with the catch-up
    /// bounded by [`MAX_FRAME_TIME`]. A rate of two banks time twice as fast
    /// and so gives twice as many ticks; a rate of zero banks nothing, which
    /// is a pause. The clock is read either way, so unpausing does not spend
    /// the time spent paused as a burst of catch-up.
    pub fn ticks_due(&mut self, rate: f64) -> u32 {
        let now = Instant::now();
        let frame_time = (now - self.last_update).as_secs_f64().min(MAX_FRAME_TIME);
        self.last_update = now;
        self.tick_accumulator += frame_time * rate;

        let mut due = 0;
        while self.tick_accumulator >= TICK_DT {
            self.tick_accumulator -= TICK_DT;
            due += 1;
        }
        due
    }

    /// Draw the world, bloom it, and layer the control panel over the top.
    ///
    /// `paint_jobs` and `textures_delta` come from egui's `run` and `tessellate`
    /// over in [`crate::app`]; `pixels_per_point` is the scale it laid out at.
    /// `view` is the piece of the world the window shows. With `capture` set,
    /// the scene is also copied out for [`Renderer::take_frames`], the whole
    /// of it whatever the view. Returns whether that copy was made: it is not
    /// when the frame is skipped because the surface wants reconfiguring.
    pub fn render(
        &mut self,
        paint_jobs: Vec<egui::ClippedPrimitive>,
        mut textures_delta: egui::TexturesDelta,
        pixels_per_point: f32,
        view: &View,
        capture: bool,
    ) -> bool {
        // Take egui's new and changed textures first, before anything that
        // could bail out. A delta is sent once and never again, so a frame that
        // gave up here without applying it would lose the font atlas for good
        // and every later frame would draw no text.
        // One texture can have several deltas queued for it in a frame, so each
        // entry is a list; they have to go on in the order egui recorded them.
        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        textures_delta.set.clear();

        // No window to draw on, while the app is in the background.
        let Some(surface) = &self.surface else {
            self.free_textures(&mut textures_delta);
            return false;
        };

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            // The surface wants reconfiguring: skip this frame and fix it.
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                surface.configure(&self.device, &self.config);
                self.free_textures(&mut textures_delta);
                return false;
            }
            // Occluded, timed out, or refused: just skip the frame.
            _ => {
                self.free_textures(&mut textures_delta);
                return false;
            }
        };

        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        // 1 to 3. The world, and its glow.
        self.renderer.draw(&mut encoder);
        // 4. Scene plus glow, onto the window: the piece of it in view.
        self.renderer.set_viewport(&self.viewport_buffer, view);
        self.renderer.composite(
            &mut encoder,
            &self.pipeline_composite,
            &surface_view,
            &self.bg_viewport,
        );
        // 4a. The same again into the capture image, if a frame is wanted,
        //     and from there into a staging buffer. The buffer is mapped
        //     after the submit below, so the copy is in the queue ahead of it.
        let staging = capture.then(|| self.renderer.capture(&mut encoder));

        // 5. egui over the top, loading what is already there rather than
        //    clearing it.
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };
        let user_cmd_bufs = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        {
            // egui's renderer wants a 'static pass; `forget_lifetime` detaches it
            // from the borrow of `surface_view`, which outlives the pass anyway.
            let mut rp = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut rp, &paint_jobs, &screen);
        }

        self.queue.submit(
            user_cmd_bufs
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        self.queue.present(frame);

        if let Some(buffer) = staging {
            self.renderer.queue_readback(buffer);
        }

        // Free whatever egui retired this frame, after the submit so nothing is
        // dropped while commands still in flight refer to it.
        self.free_textures(&mut textures_delta);
        true
    }

    /// Hand back the textures egui has finished with, and leave the delta empty.
    /// Every path out of [`State::render`] goes through this, including the ones
    /// that gave up on the frame, so nothing egui asked for is ever left undone.
    fn free_textures(&mut self, textures_delta: &mut egui::TexturesDelta) {
        for id in &textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        textures_delta.clear();
    }
}

#[cfg(test)]
mod tests {
    use wgpu::naga;

    /// The drawing shaders are hand-written WGSL that wgpu only compiles at
    /// launch, so a slip in one would otherwise show up as a crash on opening
    /// the window. This runs them through the same front end and validator.
    fn validates(name: &str, source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("{name} does not parse: {}", err.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        )
        .validate(&module)
        .unwrap_or_else(|err| panic!("{name} is not valid: {err:?}"));
    }

    #[test]
    fn the_drawing_shaders_are_valid_wgsl() {
        validates("scene.wgsl", include_str!("scene.wgsl"));
        validates("bloom.wgsl", include_str!("bloom.wgsl"));
    }
}
